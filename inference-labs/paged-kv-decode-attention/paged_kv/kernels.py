"""CUDA/Triton implementation. Metadata has already been validated on the host."""

from contextlib import nullcontext

import triton
import triton.language as tl


@triton.jit
def _paged_partials(
    Q, K, V, TABLE, LENGTHS, STATS, PARTIALS,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TABLE_SLOTS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
):
    split = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    kv_head = head // (QUERY_HEADS // KV_HEADS)
    dims = tl.arange(0, HEAD_DIM)
    positions = tl.arange(0, PAGE_SIZE)

    query_row = batch * QUERY_HEADS + head
    query = tl.load(Q + query_row.to(tl.int64) * HEAD_DIM + dims).to(tl.float32)
    length = tl.load(LENGTHS + batch)
    first_page = split * PAGES_PER_SPLIT
    end_page = tl.minimum(first_page + PAGES_PER_SPLIT, tl.cdiv(length, PAGE_SIZE))

    max_logit = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    weighted = tl.full((HEAD_DIM,), 0.0, tl.float32)

    for logical in range(first_page, end_page):
        page = tl.load(TABLE + batch * TABLE_SLOTS + logical).to(tl.int64)
        cache_head = page * KV_HEADS + kv_head
        cache_offset = (
            cache_head * (PAGE_SIZE * HEAD_DIM)
            + positions[:, None] * HEAD_DIM
            + dims[None, :]
        )
        valid = logical * PAGE_SIZE + positions < length
        keys = tl.load(K + cache_offset, valid[:, None], other=0).to(tl.float32)
        values = tl.load(V + cache_offset, valid[:, None], other=0).to(tl.float32)
        logits = tl.sum(keys * query[None, :], axis=1) * SCALE
        logits = tl.where(valid, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, axis=0))
        correction = tl.exp(max_logit - next_max)
        weights = tl.exp(logits - next_max)
        denominator = denominator * correction + tl.sum(weights, axis=0)
        weighted = weighted * correction + tl.sum(weights[:, None] * values, axis=0)
        max_logit = next_max

    partial_row = query_row.to(tl.int64) * SPLITS + split
    tl.store(STATS + partial_row * 2, max_logit)
    tl.store(STATS + partial_row * 2 + 1, denominator)
    tl.store(PARTIALS + partial_row * HEAD_DIM + dims, weighted)


@triton.jit
def _merge_partials(
    STATS, PARTIALS, OUTPUT,
    HEAD_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
):
    query_row = tl.program_id(0).to(tl.int64)
    splits = tl.arange(0, SPLIT_BLOCK)
    dims = tl.arange(0, HEAD_DIM)
    rows = query_row * SPLITS + splits
    max_logits = tl.load(STATS + rows * 2, splits < SPLITS, other=-float("inf"))
    denominators = tl.load(STATS + rows * 2 + 1, splits < SPLITS, other=0.0)
    global_max = tl.max(max_logits, axis=0)
    has_tokens = tl.sum(denominators, axis=0) > 0.0
    safe_max = tl.where(has_tokens, global_max, 0.0)
    corrections = tl.exp(max_logits - safe_max)
    denominator = tl.sum(denominators * corrections, axis=0)

    weighted = tl.load(
        PARTIALS + rows[:, None] * HEAD_DIM + dims[None, :],
        mask=splits[:, None] < SPLITS,
        other=0.0,
    )
    numerator = tl.sum(weighted * corrections[:, None], axis=0)
    output = numerator / tl.where(has_tokens, denominator, 1.0)
    tl.store(OUTPUT + query_row * HEAD_DIM + dims, output)


def launch(query, key, value, bound):
    """Launch on the current device and stream. Caller keeps cache metadata current."""
    import torch

    plan = bound.plan
    batch, query_heads, head_dim = plan.query_shape
    # The interpreter smoke test invokes these same launches with CPU tensors.
    device_scope = torch.cuda.device(query.device) if query.is_cuda else nullcontext()
    with device_scope:
        output = torch.empty_like(query)
        stats = torch.empty((batch, query_heads, plan.splits, 2), device=query.device, dtype=torch.float32)
        partials = torch.empty((batch, query_heads, plan.splits, head_dim), device=query.device, dtype=torch.float32)
        _paged_partials[(plan.splits, query_heads, batch)](
            query, key, value, bound.table, bound.lengths, stats, partials,
            query_heads, plan.kv_heads, head_dim, plan.page_table.shape[1],
            plan.page_size, plan.pages_per_split, plan.splits, head_dim ** -0.5,
            num_warps=4,
        )
        _merge_partials[(batch * query_heads,)](
            stats, partials, output, head_dim, plan.splits, triton.next_power_of_2(plan.splits),
            num_warps=4 if plan.splits <= 32 else 8,
        )
    return output

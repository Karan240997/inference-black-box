"""Set up trusted cache metadata and run independent CPU implementations."""

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

MAX_SPLITS = 128
MAX_PAGES_PER_SPLIT = 32
SUPPORTED_PAGE_SIZES = (16, 32)
SUPPORTED_HEAD_DIMS = (32, 64, 128)


@dataclass(frozen=True, eq=False)
class DecodePlan:
    page_table: np.ndarray
    lengths: np.ndarray
    physical_pages: int
    page_size: int
    query_heads: int
    kv_heads: int
    head_dim: int
    pages_per_split: int
    splits: int

    @property
    def query_shape(self):
        return (len(self.lengths), self.query_heads, self.head_dim)

    @property
    def cache_shape(self):
        return (self.physical_pages, self.kv_heads, self.page_size, self.head_dim)

    @property
    def scratch_bytes(self):
        batch_size = len(self.lengths)
        return batch_size * self.query_heads * self.splits * (self.head_dim + 2) * 4


def build_plan(
    page_table,
    lengths,
    cache_shape,
    query_shape,
    *,
    pages_per_split=None,
    sm_count=None,
):
    """Validate page ownership bounds before uploading immutable metadata."""
    table = np.asarray(page_table)
    lengths = np.asarray(lengths)
    if table.ndim != 2 or lengths.ndim != 1 or len(table) != len(lengths):
        raise ValueError("page table must be [batch, slots] and lengths [batch]")
    if table.dtype.kind not in "iu" or lengths.dtype.kind not in "iu":
        raise ValueError("page indices and lengths must be integers")

    physical_pages, kv_heads, page_size, head_dim = cache_shape
    batch_size, query_heads, query_dim = query_shape
    if batch_size != len(lengths) or not 0 < batch_size <= 65535:
        raise ValueError("query batch must match page metadata and be in [1, 65535]")
    if not 0 < kv_heads <= query_heads <= 65535 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by positive KV heads")
    if batch_size * query_heads > np.iinfo(np.int32).max:
        raise ValueError("batch times query heads exceeds the CUDA merge grid limit")
    if page_size not in SUPPORTED_PAGE_SIZES or head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError("unsupported page size or cache head dimension")
    if head_dim != query_dim or not 0 < physical_pages <= np.iinfo(np.int32).max:
        raise ValueError("query and cache head dimensions or cache page count are invalid")

    # Check metadata in its input width before converting to CUDA int32.
    if np.any(lengths < 0) or np.any(lengths > table.shape[1] * page_size):
        raise ValueError("sequence length exceeds its page table")
    longest = int(lengths.max())
    max_live_pages = ceil(longest / page_size)
    if max_live_pages > MAX_SPLITS * MAX_PAGES_PER_SPLIT:
        raise ValueError("sequence exceeds the supported split count")
    for row, length in zip(table, lengths):
        active_pages = row[:ceil(int(length) / page_size)]
        if np.any(active_pages < 0) or np.any(active_pages >= physical_pages):
            raise ValueError("active page id is out of the physical cache")

    if pages_per_split is None:
        # Put roughly two CTAs per SM in flight when batch * heads is small.
        # This is a starting heuristic. The benchmark exposes an override.
        target_splits = 1 if sm_count is None else ceil(2 * sm_count / (batch_size * query_heads))
        adaptive = max(2, min(16, ceil(max_live_pages / max(1, target_splits))))
        pages_per_split = max(adaptive, ceil(max_live_pages / MAX_SPLITS))
    if not isinstance(pages_per_split, int) or not 1 <= pages_per_split <= MAX_PAGES_PER_SPLIT:
        raise ValueError("pages_per_split must be an integer between 1 and 32")
    splits = max(1, ceil(max_live_pages / pages_per_split))
    if splits > MAX_SPLITS:
        raise ValueError("increase pages_per_split to keep the split count at or below 128")

    # Ignore inactive slots, including stale IDs from previously released pages.
    # Keep one safe column for the all-empty case.
    compact_table = np.zeros((batch_size, max(1, max_live_pages)), dtype=np.int32)
    for destination, row, length in zip(compact_table, table, lengths):
        live_pages = ceil(int(length) / page_size)
        destination[:live_pages] = row[:live_pages]
    compact_table.flags.writeable = False
    lengths = lengths.astype(np.int32, copy=True)
    lengths.flags.writeable = False
    return DecodePlan(
        compact_table, lengths, physical_pages, page_size,
        query_heads, kv_heads, head_dim, pages_per_split, splits,
    )


def _validate_shapes(query, key, value, plan):
    if query.shape != plan.query_shape or key.shape != plan.cache_shape or value.shape != key.shape:
        raise ValueError("Q, K and V shapes must match the plan")


def materialized_reference(query, key, value, plan):
    """Gather a complete logical sequence, then compute attention in float64."""
    _validate_shapes(query, key, value, plan)
    output = np.zeros(plan.query_shape, dtype=np.float64)
    group_size = plan.query_heads // plan.kv_heads
    scale = 1 / sqrt(plan.head_dim)
    for batch, length in enumerate(plan.lengths):
        if length == 0:
            continue
        ids = plan.page_table[batch, :ceil(int(length) / plan.page_size)]
        for head in range(plan.query_heads):
            kv_head = head // group_size
            keys = key[ids, kv_head].reshape(-1, plan.head_dim)[:length].astype(np.float64)
            values = value[ids, kv_head].reshape(-1, plan.head_dim)[:length].astype(np.float64)
            logits = keys @ query[batch, head].astype(np.float64) * scale
            weights = np.exp(logits - logits.max())
            output[batch, head] = (weights / weights.sum()) @ values
    return output


def split_reference(query, key, value, plan):
    """Exercise the kernel's split layout and online softmax using NumPy."""
    _validate_shapes(query, key, value, plan)
    output = np.zeros(plan.query_shape, dtype=np.float64)
    group_size = plan.query_heads // plan.kv_heads
    scale = 1 / sqrt(plan.head_dim)
    for batch, length in enumerate(plan.lengths.tolist()):
        live_pages = ceil(length / plan.page_size)
        for head in range(plan.query_heads):
            kv_head = head // group_size
            vector = query[batch, head].astype(np.float64)
            partials = []
            for start in range(0, live_pages, plan.pages_per_split):
                max_logit = -np.inf
                denominator = 0.0
                weighted = np.zeros(plan.head_dim, dtype=np.float64)
                for logical in range(start, min(start + plan.pages_per_split, live_pages)):
                    physical = plan.page_table[batch, logical]
                    remaining = min(plan.page_size, length - logical * plan.page_size)
                    keys = key[physical, kv_head, :remaining].astype(np.float64)
                    values = value[physical, kv_head, :remaining].astype(np.float64)
                    logits = keys @ vector * scale
                    next_max = max(max_logit, logits.max())
                    correction = np.exp(max_logit - next_max)
                    weights = np.exp(logits - next_max)
                    denominator = denominator * correction + weights.sum()
                    weighted = weighted * correction + weights @ values
                    max_logit = next_max
                partials.append((max_logit, denominator, weighted))
            if partials:
                global_max = max(part[0] for part in partials)
                corrections = [np.exp(part[0] - global_max) for part in partials]
                denominator = sum(weight * part[1] for weight, part in zip(corrections, partials))
                numerator = sum(weight * part[2] for weight, part in zip(corrections, partials))
                output[batch, head] = numerator / denominator
    return output


def fixture(batch, query_heads, kv_heads, head_dim, page_size, length, seed):
    """Generate seeded ragged requests, random physical placement and a shared prefix page."""
    rng = np.random.default_rng(seed)
    lengths = np.linspace(length, 0 if batch >= 3 else length, batch, dtype=np.int32)
    slots = ceil(length / page_size)
    table = np.full((batch, slots), -1, dtype=np.int32)
    rows = [ceil(int(row_length) / page_size) for row_length in lengths]
    physical_pages = 1 + sum(max(0, row - 1) for row in rows)
    placement = iter(rng.permutation(physical_pages))
    shared_page = next(placement)
    for row, live_pages in enumerate(rows):
        if live_pages:
            table[row, 0] = shared_page
            table[row, 1:live_pages] = [next(placement) for _ in range(live_pages - 1)]
    query = rng.standard_normal((batch, query_heads, head_dim), dtype=np.float32)
    shape = (physical_pages, kv_heads, page_size, head_dim)
    return query, rng.standard_normal(shape, dtype=np.float32), rng.standard_normal(shape, dtype=np.float32), table, lengths

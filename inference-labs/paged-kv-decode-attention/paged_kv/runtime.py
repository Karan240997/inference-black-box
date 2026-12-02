"""Bind decode metadata and select a CUDA backend."""

from dataclasses import dataclass
from importlib.util import find_spec

from .reference import _validate_shapes


@dataclass(frozen=True)
class BoundPlan:
    plan: object
    table: object
    lengths: object


def bind(plan, device):
    """Upload stable metadata once. Rebuild as sequence lengths or page IDs change."""
    import torch

    table = torch.tensor(plan.page_table, device=device, dtype=torch.int32)
    lengths = torch.tensor(plan.lengths, device=device, dtype=torch.int32)
    return BoundPlan(plan, table, lengths)


def _triton_limit(query, key, value):
    import torch

    if query.device.type != "cuda" or not torch.version.cuda:
        return "the Triton path requires an NVIDIA CUDA device"
    if torch.cuda.get_device_capability(query.device) < (8, 0):
        return "the Triton path requires compute capability 8.0 or higher"
    if query.dtype not in (torch.float16, torch.bfloat16):
        return "the Triton path requires float16 or bfloat16 input"
    if not all(tensor.is_contiguous() for tensor in (query, key, value)):
        return "the Triton path requires contiguous input"
    if find_spec("triton") is None:
        return "Triton is unavailable"
    return None


def select_backend(query, key, value, bound, requested):
    _validate_shapes(query, key, value, bound.plan)
    if not (query.device == key.device == value.device == bound.table.device):
        raise ValueError("tensors and bound metadata must share a device")
    if not (query.dtype == key.dtype == value.dtype and query.is_floating_point()):
        raise ValueError("Q, K and V must share a floating-point dtype")
    if requested == "torch":
        return "torch", None
    reason = _triton_limit(query, key, value)
    if requested == "auto":
        return ("torch", reason) if reason else ("triton", None)
    if requested == "triton":
        if reason:
            raise RuntimeError(reason)
        return "triton", None
    raise ValueError("requested backend must be auto, torch or triton")


def torch_materialized(query, key, value, bound):
    """Group Q heads without repeating KV. Materialize logical K/V once per KV head."""
    import torch

    plan = bound.plan
    batch, query_heads, dim = plan.query_shape
    kv_heads = plan.kv_heads
    slots = bound.table.shape[1]
    table = bound.table.reshape(-1)
    key = key.index_select(0, table).reshape(batch, slots, kv_heads, plan.page_size, dim)
    value = value.index_select(0, table).reshape(batch, slots, kv_heads, plan.page_size, dim)
    key = key.transpose(1, 2).reshape(batch, kv_heads, slots * plan.page_size, dim)
    value = value.transpose(1, 2).reshape(batch, kv_heads, slots * plan.page_size, dim)
    grouped_query = query.reshape(batch, kv_heads, query_heads // kv_heads, dim).float()
    scores = (grouped_query @ key.float().transpose(-1, -2)) * (dim ** -0.5)
    positions = torch.arange(slots * plan.page_size, device=query.device)
    mask = positions[None, :] < bound.lengths[:, None]
    scores = scores.masked_fill(~mask[:, None, None, :], -float("inf"))
    scores = torch.where(bound.lengths[:, None, None, None] > 0, scores, 0.0)
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = probabilities.masked_fill(~mask[:, None, None, :], 0.0)
    value = value.masked_fill(~mask[:, None, :, None], 0.0)
    return (probabilities @ value.float()).reshape(plan.query_shape).to(query.dtype)


def resolve_attention(query, key, value, bound, requested="auto"):
    """Return the implementation and a routing record for a stable input signature."""
    backend, reason = select_backend(query, key, value, bound, requested)
    if backend == "torch":
        return torch_materialized, backend, reason
    from .kernels import launch

    return launch, backend, reason

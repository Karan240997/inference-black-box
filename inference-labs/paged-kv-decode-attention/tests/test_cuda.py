from importlib.util import find_spec
import unittest

import numpy as np

from paged_kv.reference import build_plan, fixture, materialized_reference
from paged_kv.runtime import bind, resolve_attention, torch_materialized


if find_spec("torch") is not None:
    import torch
else:
    torch = None


def supports_cuda_kernel():
    return (
        torch is not None
        and bool(torch.version.cuda)
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (8, 0)
        and find_spec("triton") is not None
    )


@unittest.skipUnless(supports_cuda_kernel(), "requires NVIDIA CUDA SM80+ and Triton")
class DecodeCudaTests(unittest.TestCase):
    def test_fp16_and_bf16_parity_with_zero_and_max_split_lengths(self):
        device = torch.device("cuda")
        cases = [
            (0, 2, 64, 16, torch.float16),
            (259, 2, 64, 16, torch.bfloat16),
            (2047, 1, 128, 16, torch.float16),
            (69, 3, 32, 32, torch.bfloat16),
        ]
        for length, pages_per_split, dim, page, dtype in cases:
            with self.subTest(length=length, dtype=dtype, page=page):
                q, k, v, table, lengths = fixture(3, 4, 2, dim, page, length, 17)
                plan = build_plan(table, lengths, k.shape, q.shape, pages_per_split=pages_per_split)
                q, k, v = (torch.from_numpy(t).to(device=device, dtype=dtype) for t in (q, k, v))
                reference = materialized_reference(
                    *(tensor.float().cpu().numpy() for tensor in (q, k, v)), plan,
                )
                expected = torch.from_numpy(np.asarray(reference, dtype=np.float32)).to(device=device)
                tolerance = 0.002 if dtype == torch.float16 else 0.01
                bound = bind(plan, device)
                operation, backend, _ = resolve_attention(q, k, v, bound, "triton")
                self.assertEqual(backend, "triton")
                for candidate in (operation, torch_materialized):
                    torch.testing.assert_close(
                        candidate(q, k, v, bound).float(), expected,
                        atol=tolerance, rtol=tolerance,
                    )

    def test_fp32_auto_routes_to_materialized_torch(self):
        device = torch.device("cuda")
        q, k, v, table, lengths = fixture(1, 4, 2, 32, 16, 17, 17)
        plan = build_plan(table, lengths, k.shape, q.shape)
        tensors = [torch.from_numpy(tensor).to(device=device) for tensor in (q, k, v)]
        operation, backend, reason = resolve_attention(*tensors, bind(plan, device))
        self.assertIs(operation, torch_materialized)
        self.assertEqual(backend, "torch")
        self.assertIn("requires float16 or bfloat16", reason)


if __name__ == "__main__":
    unittest.main()

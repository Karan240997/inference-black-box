from importlib.util import find_spec
import os
import unittest

from paged_kv.reference import build_plan, fixture, materialized_reference
from paged_kv.runtime import bind


@unittest.skipUnless(
    os.getenv("TRITON_INTERPRET") == "1"
    and find_spec("torch") is not None
    and find_spec("triton") is not None,
    "requires TRITON_INTERPRET=1, PyTorch and Triton",
)
class TritonInterpreterTests(unittest.TestCase):
    def test_tails_noncontiguous_pages_and_empty_sequences(self):
        import torch

        from paged_kv.kernels import launch

        for length, per_split, dtype in ((0, 1, torch.float16), (259, 2, torch.float16), (69, 3, torch.bfloat16)):
            with self.subTest(length=length, dtype=dtype):
                query, key, value, table, lengths = fixture(3, 4, 2, 32, 16, length, 17)
                plan = build_plan(table, lengths, key.shape, query.shape, pages_per_split=per_split)
                tensors = [torch.from_numpy(tensor).to(dtype) for tensor in (query, key, value)]
                bound = bind(plan, "cpu")
                expected = materialized_reference(*(tensor.float().numpy() for tensor in tensors), plan)
                actual = launch(*tensors, bound)
                tolerance = 0.002 if dtype == torch.float16 else 0.01
                torch.testing.assert_close(
                    actual.float(), torch.from_numpy(expected).float(),
                    atol=tolerance, rtol=tolerance,
                )


if __name__ == "__main__":
    unittest.main()

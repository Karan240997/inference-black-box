"""Export the same kernel without a device, using NVIDIA's public cuTile API."""
import argparse
from pathlib import Path

import cuda.tile as ct
from cuda.tile.compilation import ArrayConstraint, CallingConvention, KernelSignature, export_kernel
from tile_pnl import scenario_pnl


def contiguous_matrix(dtype):
    return ArrayConstraint(dtype, 2, index_dtype=ct.int32, stride_lower_bound_incl=0,
                           stride_constant=(None, 1), alias_groups=(), may_alias_internally=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="sm_80")
    parser.add_argument("--output", type=Path, default=Path("pnl.cubin"))
    args = parser.parse_args()
    signature = KernelSignature([contiguous_matrix(t) for t in (ct.float16, ct.float16, ct.float32)],
                                CallingConvention.cutile_python_v1())
    export_kernel(scenario_pnl, [signature], args.output, gpu_code=args.target, output_format="cubin")
    print(f"Compiled {args.target} cubin ({args.output.stat().st_size} bytes).")


if __name__ == "__main__":
    main()

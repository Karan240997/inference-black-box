"""Compile both Triton kernels for named CUDA architectures without a GPU."""

import argparse
from hashlib import sha256
from itertools import product
import json

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from .kernels import _merge_partials, _paged_partials


def compile_pair(architecture, input_type, head_dim, page_size, splits, pages_per_split):
    target = GPUTarget("cuda", architecture, 32)
    partial_types = {
        "Q": input_type,
        "K": input_type,
        "V": input_type,
        "TABLE": "*i32",
        "LENGTHS": "*i32",
        "STATS": "*fp32",
        "PARTIALS": "*fp32",
    }
    partial_constants = {
        "QUERY_HEADS": 32,
        "KV_HEADS": 8,
        "HEAD_DIM": head_dim,
        "TABLE_SLOTS": splits * pages_per_split,
        "PAGE_SIZE": page_size,
        "PAGES_PER_SPLIT": pages_per_split,
        "SPLITS": splits,
        "SCALE": head_dim ** -0.5,
    }
    merge_types = {"STATS": "*fp32", "PARTIALS": "*fp32", "OUTPUT": input_type}
    merge_constants = {
        "HEAD_DIM": head_dim,
        "SPLITS": splits,
        "SPLIT_BLOCK": triton.next_power_of_2(splits),
    }
    partial = triton.compile(
        ASTSource(_paged_partials, partial_types, constexprs=partial_constants),
        target=target, options={"num_warps": 4},
    )
    merge = triton.compile(
        ASTSource(_merge_partials, merge_types, constexprs=merge_constants),
        target=target, options={"num_warps": 4 if splits <= 32 else 8},
    )
    return {
        "architecture": f"sm_{architecture}",
        "input_type": input_type.lstrip("*"),
        "head_dim": head_dim,
        "page_size": page_size,
        "splits": splits,
        "partial_cubin_sha256": sha256(partial.asm["cubin"]).hexdigest(),
        "merge_cubin_sha256": sha256(merge.asm["cubin"]).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", type=int, nargs="+", default=[80, 90, 100])
    args = parser.parse_args()
    cases = (("*fp16", 64, 16, 9, 2), ("*bf16", 128, 32, 128, 1))
    results = [compile_pair(arch, *case) for arch, case in product(args.architecture, cases)]
    print(json.dumps({"triton": triton.__version__, "compiled": results}, indent=2))


if __name__ == "__main__":
    main()

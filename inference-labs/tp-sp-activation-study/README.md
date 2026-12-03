# What sequence parallelism saves at a tensor-parallel block boundary

At 1,024 tokens, splitting the residual stream across two CPU ranks reduced the FP32 input residual **from 512 KiB to 256 KiB per rank**. The output residual shrank by the same amount. All nine runs passed a numerical comparison with an independent unsharded forward pass.

| Tokens | TP-only residual per rank | TP + SP residual per rank |
| ---: | ---: | ---: |
| 128 | 64 KiB | 32 KiB |
| 512 | 256 KiB | 128 KiB |
| 1,024 | 512 KiB | 256 KiB |

## What ran

Two Python processes each own half the intermediate features of a single RMSNorm, ReLU MLP and residual-add block. The hidden width is 128 and the intermediate width is 512. Each process owns the matching columns of the up projection and rows of the down projection. The two configurations use the same randomly initialized weights and inputs.

- **TP only.** Both ranks normalize the full input. Each computes its MLP partial and exchanges that partial with its peer. Each applies the residual add to the fully reduced activation.
- **TP with sequence parallelism.** Each rank normalizes only its local tokens. It gathers peer tokens before the up projection. After the down projection it sends its peer's token slice, reduces its own slice and applies the local residual add.

The study measures the input and output arrays separately using their actual NumPy payload sizes. Normalized gathers, MLP temporaries, weights, pipe serialization and runtime memory are outside that measurement. The normalized gather can still span the full sequence. The ratio describes **residual boundaries**, not peak process memory or GPU throughput.

## Reproduce

From this directory, with Python and NumPy installed:

```sh
OPENBLAS_NUM_THREADS=1 python study.py > replay.json
```

[study.py](study.py) creates two spawned workers per configuration. Their connections use local interprocess communication. [results.json](results.json) records both ranks' array sizes, software versions and maximum absolute errors for three sequence lengths and seeds 7, 19 and 41. The runner compares each distributed result against a dense FP32 forward pass with absolute and relative tolerances of 1e-5. Different BLAS builds may accumulate products differently.

The sequence-parallel layout follows the principle described in [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198). The implementation and measurements here use NumPy and local processes.

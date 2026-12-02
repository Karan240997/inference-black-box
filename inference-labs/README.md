# Inference engineering labs

Original implementations and reproducible experiments with attributed research references.

| Lab | Evidence |
| --- | --- |
| [Export Guard](export-guard) | Exact CPU logit parity across five decoder shapes and eight passing tests |
| [Paged KV decode attention](paged-kv-decode-attention) | Ten CPU checks, Triton interpreter parity and 12 offline binaries for SM80, SM90 and SM100 |
| [Activation-aware INT4](quantization-study) | 45–52% lower held-out error in a synthetic CPU linear-layer experiment across three seeds |

The first two projects include portable workflow configurations in their own directories. Their READMEs detail test commands and the scope of GPU measurements.

# Which Hugging Face models pass strict export?

Five of five one-layer configurations passed a strict, dynamic-shape export on CPU. Across 20 held-out model/shape pairs, reloaded FP32 graphs reproduced the eager outputs with maximum absolute error zero. This experiment uses randomly initialized Hugging Face classes and validates the export boundary independently of checkpoint quality.

| Families | Capture | Validation |
| --- | --- | --- |
| BERT, RoBERTa, DistilBERT, OPT, GPT-2 | Batch 2, sequence 16 | (1,8), (3,12), (4,32), (2,64) for each family |

A narrow wrapper passes integer tokens and a padding mask and returns the encoder's final hidden states or the decoder's logits. Both inputs share symbolic batch and sequence dimensions. The harness selects eager attention, disables the decoder cache, runs strict export, saves and reloads the artifact, then compares its outputs against the same eager model at each held-out shape. DistilBERT emitted a lifted-tensor warning during reload and passed the numerical checks.

## Reproduce

Use Python 3.12 on CPU. From this directory:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install transformers==4.49.0
python matrix.py
```

The run overwrites [results.json](results.json). Each model entry records either an exception or one maximum absolute error per validation shape. This measures capture and serialization correctness on small configurations. Full checkpoints, cached autoregressive decode, GPU performance and arbitrary user-defined models need their own tests.

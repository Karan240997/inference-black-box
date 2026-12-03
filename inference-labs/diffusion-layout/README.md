# Does channels-last improve this denoising workload?

The baseline layout completed a four-step trajectory in **16.90 ms median**, compared with **17.19 ms** for channels-last on a single CPU thread. Final FP32 latents agreed to a worst-case relative L2 difference of **3.01 × 10⁻⁷** across six seeds. These overlapping runtime samples give no reason to choose channels-last for this configuration.

## What runs

A randomly initialized, two-stage Diffusers conditional U-Net predicts noise for four Euler steps. Its conditioning uses token embeddings plus pooled text and embedded time IDs, as in SDXL. The input is a single 4 × 16 × 16 latent. Each pair of runs starts with identical latent noise and conditioning and identical weights. The runner warms both paths and alternates the layout order to reduce ordering bias. It includes scheduler construction and denoising in the timer. The experiment has no text encoder or VAE decoder. Its output metric measures numerical drift in the continuous latent.

## Reproduce

Use Python 3.12 on CPU and run from this directory:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install diffusers==0.33.1 transformers==4.49.0 scipy
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python study.py
```

[Recorded per-seed times and latent comparison](results.json) · [Study implementation](study.py)

The timings characterize this CPU and the run conditions. A full checkpoint, GPU precision, end-to-end image latency and image quality each require separate evaluation.

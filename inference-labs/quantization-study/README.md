# Activation-aware INT4 study

An original CPU micro-experiment inspired by [AWQ by Lin et al.](https://arxiv.org/abs/2306.00978). It compares a symmetric groupwise INT4 baseline with a calibration-selected channel scaling factor. It dequantizes both candidates before the same FP64 matrix multiplication.

```sh
python -m pip install numpy
OPENBLAS_NUM_THREADS=1 python study.py
```

Each seed uses a synthetic 96×128 weight matrix, 256 calibration inputs and 512 held-out inputs with controlled activation outliers. The unscaled and scaled variants share group size 32. Alpha is selected only on calibration output error. In [the recorded results](results.json), all three seeds selected alpha 0.25 and held-out normalized mean squared error fell by 45–52%. This result applies to the synthetic layer and input distribution. Packed storage, model quality and GPU latency are outside the measured scope. [Upstream AWQ](https://github.com/mit-han-lab/llm-awq)

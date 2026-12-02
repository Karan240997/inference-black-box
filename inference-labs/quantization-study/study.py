"""Synthetic CPU study of activation-aware scaling before groupwise INT4."""
import json
import numpy as np


def dequantize(weights, group_size=32):
    groups = weights.reshape(weights.shape[0], -1, group_size)
    step = np.maximum(np.max(np.abs(groups), axis=-1, keepdims=True) / 7, 1e-12)
    levels = np.clip(np.rint(groups / step), -7, 7)
    return (levels * step).reshape(weights.shape)


def study(seed):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(96, 128))
    amplitude = np.ones(128)
    amplitude[::9] = 9
    calibration = rng.normal(size=(256, 128)) * amplitude
    held_out = rng.normal(size=(512, 128)) * amplitude
    importance = np.mean(np.abs(calibration), axis=0)

    def approximation(alpha):
        scales = importance**alpha
        return dequantize(weights * scales) / scales

    def nmse(x, candidate):
        reference = x @ weights.T
        residual = x @ candidate.T - reference
        return float(np.sum(residual**2) / np.sum(reference**2))

    grid = (0, 0.25, 0.5, 0.75, 1.0)
    selected = min(grid, key=lambda alpha: nmse(calibration, approximation(alpha)))
    return {'seed': seed, 'selected_alpha': selected,
            'unscaled_nmse': nmse(held_out, approximation(0)),
            'scaled_nmse': nmse(held_out, approximation(selected))}


if __name__ == '__main__':
    print(json.dumps([study(seed) for seed in (11, 23, 37)], indent=2))

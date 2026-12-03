"""CPU denoising regression with SDXL-style time and pooled-text conditioning."""
import copy
import json
import statistics
import time
from pathlib import Path

import diffusers
import torch
from diffusers import EulerDiscreteScheduler, UNet2DConditionModel


def denoise(unet, initial, encoder, pooled, time_ids):
    scheduler = EulerDiscreteScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(4)
    x = initial * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        z = scheduler.scale_model_input(x, t)
        prediction = unet(z, t, encoder_hidden_states=encoder,
                          added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
        x = scheduler.step(prediction, t, x).prev_sample
    return x


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(708)
    dense = UNet2DConditionModel(
        sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(16, 32), norm_num_groups=4, cross_attention_dim=16,
        attention_head_dim=(2, 4), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), addition_embed_type="text_time",
        addition_time_embed_dim=4, projection_class_embeddings_input_dim=40).eval()
    layouts = {"nchw": dense, "channels_last": copy.deepcopy(dense).to(memory_format=torch.channels_last)}
    durations = {name: [] for name in layouts}
    errors = []
    for i, seed in enumerate([0, 17, 23, 37, 41, 59, 73]):
        g = torch.Generator().manual_seed(seed)
        initial = torch.randn((1, 4, 16, 16), generator=g)
        encoder = torch.randn((1, 12, 16), generator=g)
        pooled = torch.randn((1, 16), generator=g)
        time_ids = torch.tensor([[128, 128, 0, 0, 128, 128]], dtype=torch.float32)
        outputs = {}
        order = list(layouts) if i % 2 else list(reversed(layouts))
        for name in order:
            latents = initial.contiguous(memory_format=torch.channels_last) if name == "channels_last" else initial
            start = time.perf_counter_ns()
            outputs[name] = denoise(layouts[name], latents, encoder, pooled, time_ids)
            ms = (time.perf_counter_ns() - start) / 1e6
            if i:
                durations[name].append(ms)
        if i:
            ref = outputs["nchw"]
            error = float((ref - outputs["channels_last"]).norm() / ref.norm())
            assert error < 1e-5, error
            errors.append(error)
    result = {"torch": torch.__version__, "diffusers": diffusers.__version__,
              "device": "CPU", "threads": 1, "dtype": "float32", "seed": 708, "warmup_pairs": 1,
              "measured_seeds": [17, 23, 37, 41, 59, 73], "steps": 4, "latent_shape": [1, 4, 16, 16],
              "max_relative_l2_final_latent": max(errors), "latencies_ms": durations,
              "median_trajectory_ms": {k: statistics.median(v) for k, v in durations.items()}}
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

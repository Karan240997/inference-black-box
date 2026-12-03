"""Run from this directory with CPU PyTorch and Transformers. No model download."""
import io
import json
from pathlib import Path

import torch
import transformers as hf


def build_models():
    encoder = dict(vocab_size=257, hidden_size=32, num_hidden_layers=1,
                   num_attention_heads=4, intermediate_size=64, max_position_embeddings=80)
    return {
        "BERT": (hf.BertModel, hf.BertConfig(**encoder)),
        "RoBERTa": (hf.RobertaModel, hf.RobertaConfig(**encoder)),
        "DistilBERT": (hf.DistilBertModel, hf.DistilBertConfig(
            vocab_size=257, dim=32, hidden_dim=64, n_layers=1, n_heads=4, max_position_embeddings=80)),
        "OPT": (hf.OPTForCausalLM, hf.OPTConfig(**encoder, word_embed_proj_dim=32, use_cache=False)),
        "GPT-2": (hf.GPT2LMHeadModel, hf.GPT2Config(
            vocab_size=257, n_embd=32, n_layer=1, n_head=4, n_positions=80, use_cache=False)),
    }


class FirstOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, mask):
        return self.model(input_ids=tokens, attention_mask=mask, return_dict=False)[0]


def inputs(batch, length):
    tokens = torch.randint(3, 257, (batch, length))
    masked = torch.arange(length)[None, :] < length - torch.arange(batch)[:, None] % 3
    return tokens.masked_fill(~masked, 1), masked.long()


@torch.no_grad()
def run():
    torch.manual_seed(616)
    torch.set_num_threads(1)
    batch = torch.export.Dim("batch", min=1, max=8)
    seq = torch.export.Dim("sequence", min=4, max=64)
    spec = {0: batch, 1: seq}
    result = {"torch": torch.__version__, "transformers": hf.__version__, "device": "cpu",
              "dtype": "float32", "strict": True, "seed": 616, "capture_shape": [2, 16],
              "validation_shapes": [[1, 8], [3, 12], [4, 32], [2, 64]], "models": {}}
    for name, (constructor, config) in build_models().items():
        config._attn_implementation = "eager"
        model = FirstOutput(constructor(config)).eval()
        try:
            ep = torch.export.export(model, inputs(2, 16), dynamic_shapes=(spec, spec), strict=True)
            with io.BytesIO() as archive:
                torch.export.save(ep, archive)
                archive.seek(0)
                restored = torch.export.load(archive).module()
            errors = []
            for shape in result["validation_shapes"]:
                args = inputs(*shape)
                expected, observed = model(*args), restored(*args)
                torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-5)
                errors.append(float((expected - observed).abs().max()))
            record = {"status": "pass", "max_abs_error_by_shape": errors}
        except Exception as error:
            record = {"status": "fail", "exception": type(error).__name__, "message": str(error)[:600]}
        print(name, record, flush=True)
        result["models"][name] = record
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()

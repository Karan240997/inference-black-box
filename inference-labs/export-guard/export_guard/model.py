import torch
from torch import nn
from torch.nn import functional as F

MODEL_ID = "tiny-decoder-v1"
VOCAB_SIZE = 128
WIDTH = 32
HEADS = 4
HEAD_DIM = WIDTH // HEADS


class TinyDecoder(nn.Module):
    """Small, randomly initialized prefill fixture with one attention block."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, WIDTH)
        self.pre_attention = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.projection = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, VOCAB_SIZE, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, sequence = input_ids.shape
        hidden = self.embedding(input_ids)
        qkv = self.qkv(self.pre_attention(hidden))
        qkv = qkv.reshape(batch, sequence, 3, HEADS, HEAD_DIM)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attention = attention.transpose(1, 2).reshape(batch, sequence, WIDTH)
        return self.output(hidden + self.projection(attention))


def make_model() -> TinyDecoder:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2030928)
        return TinyDecoder().eval()


def fixture(batch: int, sequence: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1000 * batch + sequence)
    return torch.randint(VOCAB_SIZE, (batch, sequence), generator=generator)

# What happens to an eight-token prompt after PyTorch export?

By Sai Karan Kondapalli

An eight-token GPT-2 prompt makes a good test for a serving endpoint. Give it an eight-column attention mask and it should return a score for every vocabulary token at each position. Give it a seven-column mask and you want an error that tells the caller exactly which input to fix. Both requests can look reasonable if the endpoint checks only that each tensor fits within a maximum length.

I used `torch.export` to put that relationship into the graph's input contract, then checked whether a saved and reloaded graph still agreed with the eager model at lengths it had never seen during capture.

## Capture once, test four other shapes

The experiment uses one-layer Hugging Face models with random weights. Each model takes token IDs and an attention mask. I gave both inputs the **same symbolic batch and sequence dimensions**. That lets a caller change the length between requests while requiring the tokens and mask within each request to have matching lengths. [PyTorch export documentation](https://docs.pytorch.org/docs/2.7/export.html)

I captured each model at batch 2, length 16, using strict export and eager attention. After saving and reloading the graph, I compared the entire output tensor with eager PyTorch. Four held-out shapes exercised a single request, padded batches, and a sequence four times the capture length.

| Model output checked | Models | Held-out shapes (batch × tokens) | Largest absolute difference |
| --- | --- | --- | --- |
| Final hidden states | BERT, RoBERTa, DistilBERT | 1 × 8, 3 × 12, 4 × 32, 2 × 64 | 0.0 |
| Vocabulary logits | OPT, GPT-2 | Same four shapes | 0.0 |

All 20 comparisons passed in CPU FP32. DistilBERT emitted a warning about a lifted tensor during reload. I would keep that warning in a release report alongside the numerical result so the next engineer can track it across framework versions. [Per-model results](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/hf-matrix/results.json)

## Try the request that should fail

On Linux with Python 3.12, run the matrix from a fresh checkout. The weights are generated locally.

```sh
git clone https://github.com/Karan240997/inference-black-box.git
cd inference-black-box
git checkout 64d3bc0049246de9bc2fdc822eee65b6cf670ae6
cd inference-labs/export-guard/hf-matrix
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install transformers==4.49.0
python matrix.py
```

From that directory, run this smaller check. The second call drops one mask column while keeping all eight tokens.

```sh
python - <<'PY'
import torch
from matrix import FirstOutput, build_models, inputs

model_class, config = build_models()["GPT-2"]
config._attn_implementation = "eager"
model = FirstOutput(model_class(config)).eval()
shape = {
    0: torch.export.Dim("batch", min=1, max=8),
    1: torch.export.Dim("sequence", min=4, max=64),
}

with torch.no_grad():
    program = torch.export.export(model, inputs(2, 16),
                                  dynamic_shapes=(shape, shape), strict=True)
    graph = program.module()
    tokens, mask = inputs(1, 8)
    print(tuple(graph(tokens, mask).shape))
    try:
        graph(tokens, mask[:, :-1])
    except RuntimeError as error:
        print(error)
    else:
        raise AssertionError("Expected a mask length mismatch")
PY
```

The valid input returned `(1, 8, 257)`. For the shorter mask, the graph reported `Expected input at *args[1].shape[1] to be equal to 8, but got 7`. That makes the fix precise. The tokenizer or batching code needs to produce a mask entry for every token position, including padding. Increasing the maximum sequence length would leave this request malformed.

These checks establish output agreement at the sampled shapes. For an inference-server release, I would repeat them with the production checkpoint, target GPU, serving precision, and KV cache enabled for decode. I would then time the requests that passed. A CPU parity result tells a developer which behavior survived export. First-token latency and throughput need their own measurements. [Experiment source](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/hf-matrix/matrix.py)

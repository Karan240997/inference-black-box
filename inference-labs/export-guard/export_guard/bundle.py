from collections import Counter
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import ZipFile

import torch

from .contract import ShapeContract
from .model import MODEL_ID, VOCAB_SIZE, TinyDecoder, fixture

SCHEMA_VERSION = 1
ATOL = 1e-6
RTOL = 1e-5
PROGRAM = "program.pt2"
WEIGHTS = "eager.pt"
MANIFEST = "manifest.json"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _payloads(bundle: Path) -> tuple[dict[str, Any], bytes, bytes]:
    with ZipFile(bundle) as contents:
        manifest = json.loads(contents.read(MANIFEST))
        if manifest["schema_version"] != SCHEMA_VERSION or manifest["model"] != MODEL_ID:
            raise ValueError("unknown bundle schema or model")
        if manifest["torch_version"] != str(torch.__version__):
            raise ValueError("bundle requires the PyTorch version used to build it")
        program_bytes = contents.read(PROGRAM)
        weight_bytes = contents.read(WEIGHTS)
    for name, data in ((PROGRAM, program_bytes), (WEIGHTS, weight_bytes)):
        if _digest(data) != manifest["sha256"][name]:
            raise ValueError(f"checksum mismatch for {name}")
    return manifest, program_bytes, weight_bytes


def read_manifest(bundle: Path) -> dict[str, Any]:
    manifest, _, _ = _payloads(bundle)
    return manifest


def _verify(
    model: TinyDecoder, program: torch.export.ExportedProgram, contract: ShapeContract
) -> list[dict[str, Any]]:
    results = []
    exported = program.module()
    with torch.inference_mode():
        for batch, sequence in contract.verification_shapes():
            inputs = fixture(batch, sequence)
            expected = model(inputs)
            actual = exported(inputs)
            if actual.shape != (batch, sequence, VOCAB_SIZE):
                raise ValueError(f"unexpected output shape for {(batch, sequence)}")
            torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
            results.append({
                "shape": [batch, sequence],
                "max_abs_error": (actual - expected).abs().max().item(),
            })
    return results


def build_bundle(model: TinyDecoder, contract: ShapeContract, output: Path) -> dict[str, Any]:
    spec = ({
        0: torch.export.Dim("batch", min=contract.batch_min, max=contract.batch_max),
        1: torch.export.Dim(
            "sequence", min=contract.sequence_min, max=contract.sequence_max
        ),
    },)
    model.eval()
    with torch.no_grad():
        program = torch.export.export(
            model, (fixture(*contract.verification_shapes()[-1]),),
            dynamic_shapes=spec, strict=True,
        )
    operators = Counter(
        str(node.target) for node in program.graph.nodes if node.op == "call_function"
    )

    program_io, weights_io = BytesIO(), BytesIO()
    torch.export.save(program, program_io)
    torch.save(model.state_dict(), weights_io)
    program_bytes, weight_bytes = program_io.getvalue(), weights_io.getvalue()
    reloaded = torch.export.load(BytesIO(program_bytes))
    eager = TinyDecoder().eval()
    eager.load_state_dict(torch.load(BytesIO(weight_bytes), weights_only=True, map_location="cpu"))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model": MODEL_ID,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "input_dtype": "int64",
        "sha256": {PROGRAM: _digest(program_bytes), WEIGHTS: _digest(weight_bytes)},
        "contract": asdict(contract),
        "graph": {
            "operators": dict(sorted(operators.items())),
            "range_constraints": {
                str(symbol): str(bounds) for symbol, bounds in program.range_constraints.items()
            },
        },
        "parity": {"atol": ATOL, "rtol": RTOL, "cases": _verify(eager, reloaded, contract)},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with ZipFile(temp_path, "w") as artifact:
            artifact.writestr(PROGRAM, program_bytes)
            artifact.writestr(WEIGHTS, weight_bytes)
            artifact.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    return manifest


class BundleRunner:
    def __init__(self, path: Path) -> None:
        manifest, program_bytes, weight_bytes = _payloads(path)
        self.contract = ShapeContract(**manifest["contract"])
        self.exported = torch.export.load(BytesIO(program_bytes)).module()
        self.eager = TinyDecoder().eval()
        self.eager.load_state_dict(
            torch.load(BytesIO(weight_bytes), weights_only=True, map_location="cpu")
        )

    @torch.inference_mode()
    def run(self, input_ids: torch.Tensor) -> tuple[str, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.int64:
            raise ValueError("expected rank-2, int64 token IDs")
        if input_ids.device.type != "cpu":
            raise ValueError("expected CPU token IDs")
        batch, sequence = input_ids.shape
        route = self.contract.decide(batch, sequence)
        if route == "reject":
            raise ValueError("shape exceeds serving limits or contains an empty dimension")
        if bool(((input_ids < 0) | (input_ids >= VOCAB_SIZE)).any()):
            raise ValueError("token ID outside fixture vocabulary")
        model = self.exported if route == "exported" else self.eager
        return route, model(input_ids)

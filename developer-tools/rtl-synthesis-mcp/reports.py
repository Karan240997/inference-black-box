"""Read local evidence for two fixed Yosys experiment IDs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {"operator": "add_operator", "ripple": "add_ripple"}
INPUT_FILES = ("rtl/adders.v", "flow.ys", "equiv.ys")


def input_hashes(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in INPUT_FILES}


def report_hash(report):
    data = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read_receipt(root):
    try:
        receipt = json.loads((root / "evidence.json").read_text())
        if receipt["format"] != 1 or not isinstance(receipt["reports"], dict):
            raise ValueError("unsupported evidence format")
        if receipt["input_sha256"] != input_hashes(root):
            return None, "stale"
        return receipt, "fresh"
    except FileNotFoundError:
        return None, "missing"
    except (ValueError, KeyError, TypeError, OSError):
        return None, "invalid"


def inspect(experiment, receipt, state):
    if state != "fresh":
        return {"experiment": experiment, "status": state}
    if experiment not in receipt["reports"]:
        return {"experiment": experiment, "status": "missing"}
    try:
        raw = receipt["reports"][experiment]
        if receipt["report_sha256"][experiment] != report_hash(raw):
            raise ValueError("stat digest mismatch")
        top = EXPERIMENTS[experiment]
        module = raw["modules"]["\\" + top]
        count = module["num_cells"]
        histogram = module["num_cells_by_type"]
        if type(count) is not int or count < 0 or not isinstance(histogram, dict):
            raise ValueError("invalid cell counts")
        if any(type(v) is not int or v < 0 for v in histogram.values()) or sum(histogram.values()) != count:
            raise ValueError("cell histogram disagrees with total")
        return {
            "experiment": experiment, "status": "fresh", "top": top,
            "generic_cells": count, "cells_by_type": histogram,
            "generator": raw["creator"], "report_sha256": report_hash(raw),
        }
    except (ValueError, KeyError, TypeError):
        return {"experiment": experiment, "status": "invalid"}


def inspect_experiment(root, experiment):
    receipt, state = read_receipt(root)
    return inspect(experiment, receipt, state)


def compare(root):
    receipt, state = read_receipt(root)
    results = {name: inspect(name, receipt, state) for name in EXPERIMENTS}
    states = {name: result["status"] for name, result in results.items()}
    if any(s != "fresh" for s in states.values()):
        return {"status": "withheld", "inputs": states}
    operator, ripple = results["operator"], results["ripple"]
    if (operator["generator"] != ripple["generator"] or receipt.get("equivalence") != "passed"
            or receipt.get("proven_bits") != 9):
        return {"status": "withheld", "reason": "compatible proven pair required"}
    operator_counts = operator["cells_by_type"]
    ripple_counts = ripple["cells_by_type"]
    cell_types = sorted(operator_counts.keys() | ripple_counts.keys())
    return {
        "status": "comparable",
        "operator_cells": operator["generic_cells"], "ripple_cells": ripple["generic_cells"],
        "ripple_minus_operator_cells": ripple["generic_cells"] - operator["generic_cells"],
        "ripple_minus_operator_by_type": {
            cell_type: ripple_counts.get(cell_type, 0) - operator_counts.get(cell_type, 0)
            for cell_type in cell_types
        },
        "proven_output_bits": receipt["proven_bits"], "measure": "generic Yosys cell count",
    }

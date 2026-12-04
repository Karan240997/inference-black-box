"""Capture Yosys cell statistics and an equivalence check into one atomic receipt."""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from reports import EXPERIMENTS, INPUT_FILES, ROOT, input_hashes, report_hash


def capture(yosys):
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in INPUT_FILES:
            destination = stage / name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        hashes = input_hashes(stage)
        shutil.copyfile(stage / "rtl/adders.v", stage / "adders.v")
        flow = (stage / "flow.ys").read_text()
        reports = {}
        for experiment, top in EXPERIMENTS.items():
            (stage / "synthesis.ys").write_text(flow.replace("TOP_MODULE", top))
            subprocess.run([yosys, "-Q", "-q", "-s", "synthesis.ys"], cwd=stage, check=True)
            stats_file = stage / "stats.json"
            report = json.loads(stats_file.read_text())
            # The compiler path in a Yosys build banner is machine-specific.
            report["creator"] = re.sub(r"(\(git sha1 [^,)]+),.*\)", r"\1)", report["creator"])
            reports[experiment] = report
            stats_file.unlink()
        proof = subprocess.run([yosys, "-Q", "-s", "equiv.ys"], cwd=stage, check=True,
                               capture_output=True, text=True)
        if "Of those cells 9 are proven and 0 are unproven." not in proof.stdout:
            raise ValueError("expected nine equivalent output bits in the proof log")
        result = {
            "format": 1, "input_sha256": hashes, "equivalence": "passed", "proven_bits": 9,
            "reports": reports, "report_sha256": {k: report_hash(v) for k, v in reports.items()},
        }
        if input_hashes(ROOT) != hashes:
            raise RuntimeError("experiment sources changed during capture")
        with tempfile.NamedTemporaryFile("w", dir=ROOT, delete=False) as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
        os.replace(out.name, ROOT / "evidence.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yosys", default="yosys", help="Yosys executable, e.g. yowasp-yosys")
    capture(parser.parse_args().yosys)

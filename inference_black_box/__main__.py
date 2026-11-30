"""Generate deterministic evidence for the standalone web demo."""

import argparse
import json
from pathlib import Path

from .replay import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export",))
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, default=Path("web/replays.json"))
    parser.add_argument("--js-output", type=Path, default=Path("web/replays.js"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the JSON canonical. The JS copy is a generated file:// adapter.
    payload = json.dumps(export(args.seed), separators=(",", ":"))
    args.output.write_text(payload + "\n", encoding="utf-8")
    args.js_output.parent.mkdir(parents=True, exist_ok=True)
    args.js_output.write_text("/* Generated from the Python simulator. */\nwindow.INFERENCE_REPLAYS = " + payload + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()

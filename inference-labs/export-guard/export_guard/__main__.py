import argparse
import json
from pathlib import Path

import torch

from .bundle import BundleRunner, build_bundle, read_manifest
from .contract import ShapeContract
from .model import fixture, make_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and validate a tiny decoder")
    parser.add_argument("command", choices=("build", "inspect", "demo"))
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "inspect":
        print(json.dumps(read_manifest(args.bundle), indent=2, sort_keys=True))
        return

    manifest = build_bundle(make_model(), ShapeContract(), args.bundle)
    if args.command == "build":
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return

    runner = BundleRunner(args.bundle)
    routes = []
    for batch, sequence in ((4, 64), (1, 40), (8, 96), (9, 96)):
        request = fixture(batch, sequence)
        try:
            route, logits = runner.run(request)
            routes.append({"shape": [batch, sequence], "route": route,
                           "logits_shape": list(logits.shape)})
        except ValueError as error:
            routes.append({"shape": [batch, sequence], "route": "reject", "reason": str(error)})
    print(json.dumps({"graph": manifest["graph"], "parity": manifest["parity"],
                      "routing": routes}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

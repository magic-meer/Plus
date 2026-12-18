from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from urdutok.experiment import expand_grid, run
from urdutok.paths import CONFIGS_DIR, ROOT


def _load_paths(config: dict) -> dict:
    paths = {key: ROOT / value for key, value in config["paths"].items()}
    paths["models"] = {
        name: yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        for name, path in config["models"].items()
    }
    paths["flops_target"] = config.get("flops_target")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the UrduTok experiment grid.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "grid.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the run ids and exit")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    specs = expand_grid(config)
    if args.dry_run:
        print("\n".join(spec.run_id for spec in specs))
        return
    paths = _load_paths(config)
    for spec in specs:
        result = run(spec, paths)
        print(f"{spec.run_id}\t{result.final_val_bpb:.4f}")


if __name__ == "__main__":
    main()

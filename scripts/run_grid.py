from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import yaml

from urdutok.experiment import expand_grid, run
from urdutok.paths import CONFIGS_DIR, ROOT, RUNS_DIR


def _load_paths(config: dict) -> dict:
    paths = {key: ROOT / value for key, value in config["paths"].items()}
    paths["models"] = {
        name: yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        for name, path in config["models"].items()
    }
    paths["flops_target"] = float(config["flops_target"]) if config.get("flops_target") is not None else None
    paths["target_bytes"] = int(config["target_bytes"]) if config.get("target_bytes") is not None else None
    return paths


def _metrics_path(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / run_id / "metrics.json"


def _failure_path(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / run_id / "failure.json"


def _is_done(path: Path) -> bool:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(loaded, dict) and loaded.get("status") == "ok"


def _write_failure(path: Path, run_id: str, exc: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"run_id": run_id, "status": "failed", "traceback": "".join(traceback.format_exception(exc))}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the UrduTok experiment grid.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "grid.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the run ids and exit")
    parser.add_argument("--only", action="append", default=[], metavar="RUN_ID", help="run only these run ids")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    specs = expand_grid(config)
    if args.only:
        known = {spec.run_id for spec in specs}
        unknown = sorted(set(args.only) - known)
        if unknown:
            raise SystemExit(f"unknown run id(s): {', '.join(unknown)}")
        specs = [spec for spec in specs if spec.run_id in set(args.only)]
    if args.dry_run:
        print("\n".join(spec.run_id for spec in specs))
        return
    paths = _load_paths(config)
    runs_dir = Path(paths.get("runs_dir", RUNS_DIR))
    failures = 0
    for spec in specs:
        metrics = _metrics_path(runs_dir, spec.run_id)
        if _is_done(metrics):
            print(f"{spec.run_id}\tskipped")
            continue
        failure = _failure_path(runs_dir, spec.run_id)
        try:
            result = run(spec, paths)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            _write_failure(failure, spec.run_id, exc)
            print(f"{spec.run_id}\tfailed: {exc}")
            continue
        failure.unlink(missing_ok=True)
        print(f"{spec.run_id}\t{result.final_val_bpb:.4f}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

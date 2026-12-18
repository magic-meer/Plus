import pytest

from urdutok.experiment import RunSpec, expand_grid, validate_metrics


def test_expand_grid_dedups_and_counts():
    cfg = {"tokenizers": ["ur-bpe-32k", "multi-bpe-32k"],
           "models": ["proxy-30m"], "budgets": ["equal_bytes"], "seeds": [0, 1]}
    specs = expand_grid(cfg)
    assert len(specs) == 4
    assert len({s.run_id for s in specs}) == 4
    assert all(isinstance(s, RunSpec) for s in specs)
    assert specs[0].run_id == "ur-bpe-32k__proxy-30m__equal_bytes__s0"


def test_validate_metrics_rejects_bad_values(tmp_path):
    d = {"run_id": "x", "tokenizer": "ur-bpe-32k", "tokenizer_sha": "ab",
         "model": "proxy-30m", "model_params_nonemb": 1, "model_params_total": 2,
         "seed": 0, "budget": "equal_bytes", "tokens_seen": 10, "bytes_seen": 20,
         "flops": 1, "val_bpb": float("nan"), "val_bpb_by_domain": {},
         "train_loss_first": 1.0, "train_loss_last": 0.5, "wall_time_s": 1.0,
         "gpu": "T4", "git_sha": "0" * 40, "config_hash": "cd", "status": "ok"}
    with pytest.raises(ValueError, match="val_bpb"):
        validate_metrics(d)

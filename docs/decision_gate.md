# Decision gate

The main grid only runs after the budget gate below passes. The gate is measured,
not estimated.

## Measure

1. Run a 20-step benchmark of the proxy model on a T4:

   ```bash
   .venv/bin/python - <<'PY'
   from urdutok.model.train import ModelConfig, train
   from urdutok.paths import DATA_DIR, RUNS_DIR

   cfg = ModelConfig(depth=8, width=576, heads=8, kv_heads=4, context=512,
                     max_steps=20, batch_tokens=8192, seed=0)
   result = train(cfg, DATA_DIR / "tokenizers" / "ur-bpe-32k",
                  DATA_DIR / "processed" / "train.jsonl",
                  DATA_DIR / "processed" / "valid.jsonl",
                  RUNS_DIR / "bench-20step")
   print(result.tokens_seen / result.wall_time_s, "tokens/s")
   PY
   ```

2. Record tokens/s from the printed value (`tokens_seen / wall_time_s`).
3. Project the planned grid: for every spec, `tokens / tokens_per_s / 3600`
   T4-hours, summed over all specs.
4. Compare the projection with the gate: 60% of the team budget. The default
   budget is 400 T4-hours, so the gate is 240 T4-hours.

## Decide

If the projection exceeds the gate, cut in this order:

1. The 130M stretch runs.
2. The equal-FLOPs runs at seed 1.
3. The 16k and 48k tokenizer arms down to one seed.

Never cut the `ur-bpe-32k` vs `multi-bpe-32k` equal-FLOPs comparison: it is the
headline comparison of the project.

Re-run the projection after each cut and stop as soon as it fits under the gate.
Record the measured tokens/s, the projection and the cuts in the run log.

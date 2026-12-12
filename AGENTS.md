# Rules for anyone (human or agent) working in this repo

1. **Real data only.** No synthetic, simulated, randomly generated or hand-made market data
   anywhere: not in experiments, tests, fixtures, mockups, screenshots or docs. Tests run on
   downloaded Bybit archives and skip when they are absent. Design work uses exports of real
   test days (`experiments/export_valley.py`). Bootstrap resampling of real results is fine.
2. **No look-ahead.** Features at origin t use only book updates with `ts <= t` and trades with
   `timestamp <= t`. Keep `tests/test_replay.py::test_features_ignore_the_future` passing.
   Targets (`y`, `z`, `sigma`) must never be features.
3. **Fixed splits.** Train / calibration / test days live in `src/valleycast/splits.py`.
   Changing them needs a dated entry in `docs/log.md` explaining why.
4. **Every number in docs/log.md comes from a committed script** whose output is in
   `results/`. No hand-entered or estimated results.
5. **Forecast ≠ liquidity** in the viewer: the model forecast is never drawn as a surface or in
   the wall colours.
6. Raw and derived Bybit data stay out of git (`data/`, `viz/data/`) until redistribution
   terms are checked.

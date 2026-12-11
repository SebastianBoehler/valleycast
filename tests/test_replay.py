import json

import numpy as np

from valleycast.replay import replay


def _write(tmp_path, msgs):
    path = tmp_path / "book.data"
    path.write_text("\n".join(json.dumps(m) for m in msgs) + "\n")
    return path


def _msg(kind, ts, u, b, a):
    return {"topic": "orderbook.200.BTCUSDT", "ts": ts, "cts": ts - 1, "type": kind,
            "data": {"s": "BTCUSDT", "u": u, "seq": u, "b": b, "a": a}}


def test_snapshot_then_deltas(tmp_path):
    path = _write(tmp_path, [
        _msg("delta", 50, 0, [["99", "1"]], []),  # before snapshot: dropped
        _msg("snapshot", 100, 1, [["100", "1"], ["99.9", "2"]], [["100.1", "3"], ["100.2", "4"]]),
        _msg("delta", 200, 2, [["100", "0"], ["100.05", "5"]], [["100.1", "1"]]),
        _msg("delta", 1500, 4, [], [["100.2", "0"]]),  # u gap + 1.3 s stall
    ])
    df, qa = replay(path, n_levels=2, bands_bps=(10,))
    assert df.height == 3
    assert qa.snapshots == 1 and qa.update_id_gaps == 1 and qa.stalls == 1
    row = df.row(1, named=True)
    assert row["bid_px_0"] == 100.05 and row["bid_sz_0"] == 5
    assert row["bid_px_1"] == 99.9
    assert row["ask_sz_0"] == 1
    assert abs(row["mid"] - 100.075) < 1e-9
    last = df.row(2, named=True)
    assert np.isnan(last["ask_px_1"])  # thin book after removal
    assert last["flags"] & 2 and last["flags"] & 4 and last["flags"] & 16


def test_depth_bands_are_cumulative(tmp_path):
    path = _write(tmp_path, [
        _msg("snapshot", 1, 1, [["100", "1"], ["99.95", "2"], ["99", "7"]], [["100.1", "1"], ["101", "5"]]),
    ])
    df, _ = replay(path, n_levels=2, bands_bps=(10, 200))
    row = df.row(0, named=True)
    assert row["bid_depth_10bp"] == 3  # 100 and 99.95 within 10 bp of mid 100.05
    assert row["bid_depth_200bp"] == 10
    assert row["ask_depth_10bp"] == 1
    assert row["ask_depth_200bp"] == 6

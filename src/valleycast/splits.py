"""Fixed whole-day, time-ordered splits. Change only with a log entry in docs/log.md."""

from datetime import date, timedelta


def _days(a: str, b: str) -> list[date]:
    d0, d1 = date.fromisoformat(a), date.fromisoformat(b)
    return [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]


TRAIN = _days("2026-10-27", "2026-11-23")  # 28 days
CALIB = _days("2026-11-24", "2026-11-28")  # 5 days
TEST = _days("2026-11-29", "2026-12-10")   # 12 days
ALL = TRAIN + CALIB + TEST

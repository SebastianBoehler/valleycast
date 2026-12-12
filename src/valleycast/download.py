"""Download Bybit public spot order-book (ob200) and trade archives, one UTC day per folder.

Each day folder gets a manifest with source URLs, sizes and SHA-256 hashes so that
replays can verify they ran on exactly the bytes that were downloaded.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

ORDERBOOK_LIST = "https://www.bybitglobal.com/x-api/quote/public/support/download/list-files"
TRADES_ROOT = "https://public.bybit.com/spot"
# market -> (listing bizType, raw folder, trades URL pattern)
MARKETS = {
    "spot": ("spot", "bybit_spot", "https://public.bybit.com/spot/{s}/{s}_{d}.csv.gz"),
    "linear": ("contract", "bybit_linear", "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"),
}
HEADERS = {
    "User-Agent": "research-client/0.1",
    "Referer": "https://www.bybit.com/derivatives/en/history-data",
}
MANIFEST_SCHEMA = "valleycast.bybit-spot-day.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(url: str, path: Path, attempts: int = 5) -> None:
    for attempt in range(1, attempts + 1):
        try:
            return _save_once(url, path)
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            if attempt == attempts:
                raise
            wait = 5 * attempt
            print(f"[retry {attempt}/{attempts}] {url}: {exc!r}; sleeping {wait}s")
            time.sleep(wait)


def _save_once(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120, headers=HEADERS) as response:
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as sink:
            tmp = Path(sink.name)
            try:
                for block in response.iter_content(1 << 20):
                    sink.write(block)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"empty download from {url}")
    tmp.replace(path)


def list_orderbook_archives(symbol: str, start: date, end: date, chunk_days: int = 7,
                            market: str = "spot") -> dict[str, str]:
    """Return {YYYY-MM-DD: url} for spot ob200 archives in [start, end].

    The listing endpoint errors on long ranges, so it is queried in short chunks.
    """
    out: dict[str, str] = {}
    lo = start
    while lo <= end:
        hi = min(end, lo + timedelta(days=chunk_days - 1))
        out.update(_list_chunk(symbol, lo, hi, market))
        lo = hi + timedelta(days=1)
    return out


def _list_chunk(symbol: str, start: date, end: date, market: str = "spot") -> dict[str, str]:
    response = requests.get(
        ORDERBOOK_LIST,
        params={
            "bizType": MARKETS[market][0], "productId": "orderbook", "symbols": symbol,
            "interval": "daily", "startDay": start.isoformat(), "endDay": end.isoformat(),
        },
        headers=HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("ret_code") != 0:
        raise RuntimeError(f"orderbook listing failed: {payload}")
    out = {}
    for item in payload["result"]["list"]:
        if item["symbol"] != symbol:
            continue
        url = item["url"]
        if urlparse(url).hostname != "quote-saver.bycsi.com":
            raise ValueError(f"unexpected download host in {url}")
        out[item["date"]] = url
    return out


def day_dir(root: Path, symbol: str, day: date, market: str = "spot") -> Path:
    return root / "raw" / MARKETS[market][1] / symbol / day.isoformat()


def download_day(symbol: str, day: date, root: Path, orderbook_url: str | None = None, market: str = "spot") -> Path:
    symbol = symbol.strip().upper()
    if not symbol.isalnum():
        raise ValueError("symbol must be alphanumeric")
    out = day_dir(root, symbol, day, market)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        return manifest_path
    if orderbook_url is None:
        found = list_orderbook_archives(symbol, day, day, market=market)
        if day.isoformat() not in found:
            raise FileNotFoundError(f"no {market} ob200 archive for {symbol} {day}")
        orderbook_url = found[day.isoformat()]
    trades_url = MARKETS[market][2].format(s=symbol, d=day.isoformat())
    ob_path, tr_path = out / "orderbook.zip", out / "trades.csv.gz"
    _save(orderbook_url, ob_path)
    _save(trades_url, tr_path)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "provider": "Bybit public historical market data",
        "category": market,
        "symbol": symbol,
        "date_utc": day.isoformat(),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "orderbook_url": orderbook_url,
        "trades_url": trades_url,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (ob_path, tr_path)},
        "notes": [
            f"ob200 {market} stream is conflated (pushed at a fixed cadence), not tick-by-tick",
            "timestamps are exchange-side (ts, cts); no local receive timestamps",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def download_range(symbol: str, start: date, end: date, root: Path, market: str = "spot") -> list[Path]:
    urls = list_orderbook_archives(symbol, start, end, market=market)
    paths = []
    day = start
    while day <= end:
        url = urls.get(day.isoformat())
        if url is None:
            print(f"[skip] {day}: no archive listed")
        else:
            paths.append(download_day(symbol, day, root, url, market=market))
            print(f"[ok]   {day}")
        day += timedelta(days=1)
    return paths


def verify_manifest(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, meta in manifest["files"].items():
        if sha256(folder / name) != meta["sha256"]:
            raise ValueError(f"hash mismatch for {folder / name}")
    return manifest

"""Shared helpers: candle-size handling, resampling, date parsing and caching.

These utilities are deliberately dependency-light (pandas + stdlib) so they can
be reused by future investment projects.
"""

from __future__ import annotations

import html as html_lib
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import requests

DateLike = Union[str, date, datetime, pd.Timestamp]

#: Project-level data cache, anchored to the package root so it resolves from
#: any working directory (e.g. notebooks living in a subfolder).
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = str(PACKAGE_ROOT / "historical_data")

VALID_CANDLE_SIZES = ("hourly", "daily", "weekly", "monthly", "quarterly", "yearly")

_CANDLE_ALIASES = {
    "hour": "hourly", "hourly": "hourly", "h": "hourly", "1h": "hourly",
    "day": "daily", "daily": "daily", "d": "daily", "1d": "daily",
    "week": "weekly", "weekly": "weekly", "w": "weekly", "1w": "weekly", "1wk": "weekly",
    "month": "monthly", "monthly": "monthly", "m": "monthly", "1m": "monthly", "1mo": "monthly",
    "quarter": "quarterly", "quarterly": "quarterly", "q": "quarterly",
    "year": "yearly", "yearly": "yearly", "annual": "yearly", "y": "yearly", "1y": "yearly",
}

_CANDLE_TO_RESAMPLE_RULE = {
    "hourly": "h",
    "daily": "D",
    "weekly": "W",
    "monthly": "ME",
    "quarterly": "QE",
    "yearly": "YE",
}

_CANDLE_TO_PERIODS_PER_YEAR = {
    "hourly": 252 * 6.5,
    "daily": 252,
    "weekly": 52,
    "monthly": 12,
    "quarterly": 4,
    "yearly": 1,
}

_CANDLE_RANK = {
    "hourly": 0,
    "daily": 1,
    "weekly": 2,
    "monthly": 3,
    "quarterly": 4,
    "yearly": 5,
}


def normalize_candle_size(candle_size: str) -> str:
    """Return the canonical candle-size name (e.g. ``"1mo"``/``"month"`` -> ``"monthly"``)."""
    key = str(candle_size).strip().lower()
    if key not in _CANDLE_ALIASES:
        raise ValueError(
            f"Unsupported candle size {candle_size!r}. "
            f"Choose from {', '.join(VALID_CANDLE_SIZES)}."
        )
    return _CANDLE_ALIASES[key]


def candle_rank(candle_size: str) -> int:
    """Granularity ordinal; higher means coarser (hourly=0 ... yearly=5)."""
    return _CANDLE_RANK[normalize_candle_size(candle_size)]


def resample_rule(candle_size: str) -> str:
    """Pandas offset alias corresponding to a candle size."""
    return _CANDLE_TO_RESAMPLE_RULE[normalize_candle_size(candle_size)]


def periods_per_year(candle_size: str) -> float:
    """Approximate number of candles per calendar year (used for annualisation)."""
    return _CANDLE_TO_PERIODS_PER_YEAR[normalize_candle_size(candle_size)]


def parse_date(value: Optional[DateLike]) -> Optional[pd.Timestamp]:
    """Parse ``None``/str/date/datetime/Timestamp into a tz-naive ``pd.Timestamp``."""
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


def resample_returns(returns: pd.Series, candle_size: str) -> pd.Series:
    """Compound a return series to a coarser candle size.

    Resampling returns is done by compounding (``(1 + r).prod() - 1``) rather
    than summing, which is the correct aggregation for percentage returns.
    """
    returns = returns.dropna()
    if returns.empty:
        return returns
    rule = resample_rule(candle_size)
    aggregated = (1.0 + returns).resample(rule).prod() - 1.0
    return aggregated.dropna()


class CacheManager:
    """Tiny JSON cache stored under ``cache_dir``.

    Keys may include ``/`` to place data in per-ticker/id subdirectories, e.g.
    ``"yfinance/AAPL/1d"`` -> ``cache_dir/yfinance/AAPL/1d.json``.  For
    backward compatibility, ``load`` falls back to the legacy flat filename
    (slashes replaced by underscores) when the structured path is missing.
    """

    def __init__(self, cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_part(part: str) -> str:
        safe = str(part).replace(os.sep, "_").replace("\\", "_").replace(":", "_")
        return safe.strip("._ ") or "_"

    def path(self, key: str) -> Path:
        parts = [self._safe_part(p) for p in str(key).replace("\\", "/").split("/") if p]
        if not parts:
            parts = ["_"]
        return self.cache_dir.joinpath(*parts).with_suffix(".json")

    def legacy_path(self, key: str) -> Path:
        safe = str(key).replace(os.sep, "_").replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe}.json"

    def _read_json(self, path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            return None

    def load(self, key: str) -> Optional[dict]:
        payload = self._read_json(self.path(key))
        if payload is not None:
            return payload
        legacy = self.legacy_path(key)
        if legacy != self.path(key):
            return self._read_json(legacy)
        return None

    def save(self, key: str, payload: dict) -> Path:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
        return path

    def exists(self, key: str) -> bool:
        if self.path(key).exists():
            return True
        legacy = self.legacy_path(key)
        return legacy != self.path(key) and legacy.exists()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def extract_json_after_token(html_text: str, token: str) -> dict:
    """Extract the JSON object assigned after ``token`` in an HTML/JS page.

    Handles both raw JSON (live Syfe pages) and HTML-escaped JSON wrapped in a
    JS template literal (archived Wayback snapshots).
    """
    token_index = html_text.find(token)
    if token_index == -1:
        raise ValueError(f"Could not find '{token}' in the page content.")

    tail = html_text[token_index:]
    backtick = tail.find("`")
    if backtick != -1:
        end = tail.find("`", backtick + 1)
        raw = tail[backtick + 1:end] if end != -1 else tail[backtick + 1:]
    else:
        brace = tail.find("{")
        if brace == -1:
            raise ValueError("Found token but no JSON object following it.")
        raw = tail[brace:]

    raw = html_lib.unescape(raw).strip()
    try:
        payload, _ = json.JSONDecoder().raw_decode(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to decode embedded JSON: {exc}") from exc
    return payload



def series_to_records(series: pd.Series) -> dict:
    """Serialise a price/return Series into a JSON-friendly ``{iso-date: value}`` map."""
    return {
        str(timestamp): (None if pd.isna(value) else float(value))
        for timestamp, value in series.items()
    }


def records_to_series(records: dict, name: Optional[str] = None) -> pd.Series:
    """Inverse of :func:`series_to_records`."""
    index = pd.to_datetime(list(records.keys()))
    values = list(records.values())
    series = pd.Series(values, index=index, name=name, dtype="float64")
    return series.sort_index()


def fetch_with_retries(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = 60,
    max_retries: int = 4,
    max_retry_seconds: int = 300,
    session: Optional[requests.Session] = None,
) -> requests.Response:
    """GET ``url`` with exponential backoff and return the response.

    Retries on connection errors and on HTTP 429/500/502/503/504, up to
    ``max_retries`` attempts and ``max_retry_seconds`` total.  Non-retryable
    HTTP errors (e.g. 404) are raised immediately.  Callers are responsible for
    validating the body (e.g. ``response.json()``) after a successful status.
    """
    last_exc: Optional[Exception] = None
    deadline = time.monotonic() + max_retry_seconds
    attempts = max(1, int(max_retries))
    getter = session.get if session is not None else requests.get

    for attempt in range(1, attempts + 1):
        try:
            response = getter(url, params=params, headers=headers, timeout=timeout)
            if response.status_code == 200:
                return response
            if response.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {response.status_code}")
            else:
                response.raise_for_status()
                last_exc = RuntimeError(f"Unexpected HTTP {response.status_code}")
        except requests.HTTPError:
            raise
        except requests.RequestException as exc:
            last_exc = exc

        remaining = deadline - time.monotonic()
        if attempt >= attempts or remaining <= 0:
            break
        time.sleep(min(2 ** (attempt - 1), 60.0, remaining))

    raise RuntimeError(
        f"Request failed after {attempt} attempts over ~{max_retry_seconds}s: {last_exc}"
    )


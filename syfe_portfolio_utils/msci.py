"""MSCI index data for Syfe country and sector attribution.

This module fetches MSCI index levels from MSCI's public index performance
endpoint and converts them to periodic simple returns.  It is used as the
country and sector factor source in place of ETF proxies.

Data source (public, unauthenticated): 
    https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph

Country/sector buckets are mapped to MSCI standard index codes (NETR, USD).
"""

from __future__ import annotations

import warnings
from typing import Dict, Sequence

import pandas as pd

from .attribution import getSyfeAllocationAttribution
from .fetch_data import DEFAULT_CACHE_DIR, BaseDataFetcher
from .market_registry import (
    SYFE_COUNTRY_TO_MSCI,
    SYFE_SECTOR_TO_MSCI,
)
from .utils import fetch_with_retries, parse_date, utc_now_iso

MSCI_GRAPH_URL = (
    "https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph"
)
MSCI_PERFORMANCE_URL = "https://www.msci.com/indexes/api/index/performance"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.msci.com/",
}

SECTOR_ORDER: Sequence[str] = [
    "Energy",
    "Materials",
    "Industrials",
    "Consumer Discretionary",
    "Health Care",
    "Information Technology",
    "Communication Services",
    "Utilities",
    "Financials",
    "Consumer Staples",
    "Real Estate",
    "Other",
    "Cash and/or Derivatives",
]


class MSCIDataFetcher(BaseDataFetcher):
    """Download and cache MSCI index levels/returns."""

    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        timeout: int = 60,
        max_retries: int = 4,
        max_retry_seconds: int = 300,
    ) -> None:
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.max_retry_seconds = int(max_retry_seconds)

    def _request_json(self, url: str, params: dict) -> dict:
        response = fetch_with_retries(
            url,
            params=params,
            headers=DEFAULT_HEADERS,
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_retry_seconds=self.max_retry_seconds,
        )
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError(
                "MSCI returned non-JSON response (possible challenge/rate limit)."
            ) from exc

    def _download_levels_graph(
        self,
        index_code: str,
        variant: str,
        currency: str,
        start_date: str,
        end_date: str,
        frequency: str,
    ) -> pd.DataFrame:
        freq = "END_OF_MONTH" if str(frequency).lower().startswith("m") else "DAILY"
        params = {
            "currency_symbol": currency,
            "index_variant": variant,
            "start_date": pd.Timestamp(start_date).strftime("%Y%m%d"),
            "end_date": pd.Timestamp(end_date).strftime("%Y%m%d"),
            "data_frequency": freq,
            "index_codes": index_code,
        }
        payload = self._request_json(MSCI_GRAPH_URL, params)
        levels = (payload.get("indexes") or {}).get("INDEX_LEVELS") or []
        frame = pd.DataFrame(levels)
        if frame.empty:
            return pd.DataFrame(columns=["date", "level"])
        frame = frame.rename(columns={"calc_date": "date", "level_eod": "level"})
        frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d", errors="coerce")
        frame["level"] = pd.to_numeric(frame["level"], errors="coerce")
        frame = frame.dropna(subset=["date", "level"])
        return frame[["date", "level"]].sort_values("date")

    def _download_levels_performance_api(
        self,
        index_code: str,
        variant: str,
        currency: str,
        start_date: str,
        end_date: str,
        frequency: str,
    ) -> pd.DataFrame:
        params = {
            "indexCode": index_code,
            "variant": variant,
            "currency": currency,
            "frequency": "monthly" if str(frequency).lower().startswith("m") else "daily",
            "baseValue100": "false",
            "startDate": pd.Timestamp(start_date).strftime("%Y-%m-%d"),
            "endDate": pd.Timestamp(end_date).strftime("%Y-%m-%d"),
        }
        payload = self._request_json(MSCI_PERFORMANCE_URL, params)
        perf = payload.get("performance") or payload.get("indexes") or []
        if isinstance(perf, dict):
            perf = perf.get("INDEX_LEVELS") or perf.get("indexLevels") or []
        frame = pd.DataFrame(perf)
        if frame.empty:
            return pd.DataFrame(columns=["date", "level"])
        ren = {}
        for c in frame.columns:
            lc = str(c).lower()
            if lc in ("calc_date", "calcdate", "date", "periodenddate"):
                ren[c] = "date"
            elif lc in ("level_eod", "level", "indexlevel", "value"):
                ren[c] = "level"
        frame = frame.rename(columns=ren)
        if "date" not in frame.columns or "level" not in frame.columns:
            return pd.DataFrame(columns=["date", "level"])
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["level"] = pd.to_numeric(frame["level"], errors="coerce")
        frame = frame.dropna(subset=["date", "level"])
        return frame[["date", "level"]].sort_values("date")

    def get_index_levels(
        self,
        index_code: str,
        start_date=None,
        end_date=None,
        variant: str = "NETR",
        currency: str = "USD",
        frequency: str = "monthly",
        force_refresh: bool = False,
    ) -> pd.Series:
        code = str(index_code).strip()
        variant = str(variant).upper()
        currency = str(currency).upper()
        freq = "monthly" if str(frequency).lower().startswith("m") else "daily"
        start = parse_date(start_date) or pd.Timestamp("2000-01-01")
        end = parse_date(end_date) or pd.Timestamp.today().normalize()
        cache_key = f"msci/{code}/{variant}_{currency}_{freq}"
        start_s = start.strftime("%Y-%m-%d")
        end_s = end.strftime("%Y-%m-%d")

        if self.use_cache and not force_refresh:
            cached = self.cache.load(cache_key)
            if cached and cached.get("levels"):
                frame = pd.DataFrame(cached["levels"])
                frame["date"] = pd.to_datetime(frame["date"])
                frame["level"] = pd.to_numeric(frame["level"], errors="coerce")
                frame = frame.dropna()
                cstart = pd.Timestamp(cached.get("start_date", frame["date"].min()))
                cend = pd.Timestamp(cached.get("end_date", frame["date"].max()))
                if cstart <= start and cend >= end - pd.Timedelta(days=32):
                    out = frame[(frame["date"] >= start) & (frame["date"] <= end + pd.Timedelta(days=31))]
                    series = pd.Series(out["level"].values, index=pd.DatetimeIndex(out["date"]), name=code)
                    return series.sort_index()

        try:
            frame = self._download_levels_graph(code, variant, currency, start_s, end_s, freq)
        except Exception as exc:
            warnings.warn(f"MSCI graph endpoint failed for {code}: {exc}; trying performance endpoint.")
            frame = self._download_levels_performance_api(code, variant, currency, start_s, end_s, freq)
        if frame.empty:
            raise ValueError(f"No MSCI levels returned for index code {code!r}.")

        payload = {
            "source": "msci",
            "index_code": code,
            "variant": variant,
            "currency": currency,
            "frequency": freq,
            "start_date": start_s,
            "end_date": end_s,
            "fetched_at": utc_now_iso(),
            "levels": [
                {"date": d.strftime("%Y-%m-%d"), "level": float(v)}
                for d, v in zip(frame["date"], frame["level"])
            ],
        }
        if self.use_cache:
            existing = self.cache.load(cache_key)
            if existing and existing.get("levels"):
                old = pd.DataFrame(existing["levels"])
                old["date"] = pd.to_datetime(old["date"])
                old["level"] = pd.to_numeric(old["level"], errors="coerce")
                merged = pd.concat([old[["date", "level"]], frame[["date", "level"]]], ignore_index=True)
                merged = merged.dropna().drop_duplicates(subset=["date"]).sort_values("date")
                payload["levels"] = [
                    {"date": d.strftime("%Y-%m-%d"), "level": float(v)}
                    for d, v in zip(merged["date"], merged["level"])
                ]
                payload["start_date"] = str(pd.Timestamp(existing.get("start_date", payload["start_date"])).date())
                payload["end_date"] = str(max(pd.Timestamp(existing.get("end_date", end_s)), end).date())
                frame = merged
            self.cache.save(cache_key, payload)

        mask = (frame["date"] >= start) & (frame["date"] <= end + pd.Timedelta(days=31))
        out = frame.loc[mask]
        series = pd.Series(out["level"].astype(float).values, index=pd.DatetimeIndex(out["date"]), name=code)
        series = series[~series.index.duplicated(keep="last")].sort_index()
        return series

    def get_returns(
        self,
        index_code: str,
        start_date=None,
        end_date=None,
        variant: str = "NETR",
        currency: str = "USD",
        frequency: str = "monthly",
        force_refresh: bool = False,
    ) -> pd.Series:
        start = parse_date(start_date)
        end = parse_date(end_date)
        # Fetch one extra month before start so the first in-window month has a
        # prior level for pct_change (avoids missing first-month return/backfill).
        level_start = (start - pd.DateOffset(months=1)) if start is not None else None
        levels = self.get_index_levels(
            index_code,
            start_date=level_start,
            end_date=end_date,
            variant=variant,
            currency=currency,
            frequency=frequency,
            force_refresh=force_refresh,
        )
        if levels.empty:
            return pd.Series(dtype="float64")
        freq = "monthly" if str(frequency).lower().startswith("m") else "daily"
        if freq == "monthly":
            levels = levels.resample("ME").last().dropna()
        returns = levels.pct_change().dropna()
        if start is not None:
            returns = returns[returns.index > start]
        if end is not None:
            returns = returns[returns.index <= end + pd.Timedelta(days=31)]
        returns.name = str(index_code)
        return returns


def getMSCIIndexReturns(
    index_code: str,
    start_date=None,
    end_date=None,
    variant: str = "NETR",
    currency: str = "USD",
    frequency: str = "monthly",
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.Series:
    fetcher = MSCIDataFetcher(cache_dir=cache_dir, use_cache=use_cache)
    return fetcher.get_returns(
        index_code,
        start_date=start_date,
        end_date=end_date,
        variant=variant,
        currency=currency,
        frequency=frequency,
        force_refresh=force_refresh,
    )


def _build_bucket_returns(
    mapping: Dict[str, str],
    start_date,
    end_date,
    use_cache: bool,
    cache_dir: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    fetcher = MSCIDataFetcher(cache_dir=cache_dir, use_cache=use_cache)
    series: Dict[str, pd.Series] = {}
    for name, code in mapping.items():
        if code is None or (isinstance(code, (int, float)) and float(code) == 0.0):
            continue
        try:
            s = fetcher.get_returns(
                str(code),
                start_date=start_date,
                end_date=end_date,
                variant="NETR",
                currency="USD",
                frequency="monthly",
                force_refresh=force_refresh,
            )
            if s.empty:
                warnings.warn(f"No MSCI returns for {name!r} (code {code}).")
                continue
            s.index = (pd.to_datetime(s.index) + pd.offsets.MonthEnd(0)).normalize()
            s = s[~s.index.duplicated(keep="last")]
            s.name = name
            series[name] = s
        except Exception as exc:
            warnings.warn(f"Could not load MSCI index for {name!r} (code {code}): {exc}")
    if not series:
        raise ValueError("No MSCI bucket returns could be loaded.")
    return pd.DataFrame(series).sort_index()


def getMSCICountryReturns(
    start_date=None,
    end_date=None,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    return _build_bucket_returns(
        SYFE_COUNTRY_TO_MSCI, start_date, end_date, use_cache, cache_dir, force_refresh
    )


def getMSCISectorReturns(
    start_date=None,
    end_date=None,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    frame = _build_bucket_returns(
        SYFE_SECTOR_TO_MSCI, start_date, end_date, use_cache, cache_dir, force_refresh
    )
    frame["Cash and/or Derivatives"] = 0.0
    try:
        acwi = getMSCIIndexReturns(
            "892400",
            start_date,
            end_date,
            use_cache=use_cache,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
        )
        acwi.index = (pd.to_datetime(acwi.index) + pd.offsets.MonthEnd(0)).normalize()
        frame["Other"] = acwi
    except Exception:
        frame["Other"] = 0.0
    frame = frame.sort_index().ffill().bfill()
    ordered = [c for c in SECTOR_ORDER if c in frame.columns]
    return frame[ordered]


def getSyfeMSCIAllocationAttribution(
    fund_name: str,
    dataset: str = "country",
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    cache_dir: str = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    weight_shift: bool = True,
    force_refresh: bool = False,
) -> "ReturnAttribution":
    """MSCI-backed country/sector attribution (delegates to the unified
    :func:`attribution.getSyfeAllocationAttribution` with ``source="msci"``.)"""
    return getSyfeAllocationAttribution(
        fund_name,
        dataset,
        start_date,
        end_date,
        source="msci",
        candle_size=candle_size,
        cache_dir=cache_dir,
        use_cache=use_cache,
        weight_shift=weight_shift,
        force_refresh=force_refresh,
    )

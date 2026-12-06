"""Data fetchers for Syfe model portfolios and Yahoo Finance assets.

Public API
----------
- :func:`getSyfeFundReturns`      -- periodic returns for a Syfe ``/core/<name>`` portfolio.
- :func:`getSyfeFundComposition`  -- holdings/composition for a Syfe portfolio.
- :func:`getYFinanceReturns`      -- periodic returns for any Yahoo Finance ticker.

Every fetcher writes its raw response to a local JSON file under
``historical_data`` (configurable) and reads from that cache on subsequent
calls, unless ``use_cache=False``.
"""

from __future__ import annotations

import json
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd
import requests

from .utils import (
    DEFAULT_CACHE_DIR,
    CacheManager,
    candle_rank,
    extract_json_after_token,
    fetch_with_retries,
    normalize_candle_size,
    parse_date,
    records_to_series,
    resample_returns,
    resample_rule,
    series_to_records,
    utc_now_iso,
)

SYFE_BASE_URL = "https://www.syfe.com/core/{name}"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
SYFE_PORTFOLIO_TOKEN = "portfolioDataStringified"

_LOOKBACK_BUFFER = {
    "hourly": pd.Timedelta(days=3),
    "daily": pd.Timedelta(days=7),
    "weekly": pd.Timedelta(days=21),
    "monthly": pd.Timedelta(days=45),
    "quarterly": pd.Timedelta(days=120),
    "yearly": pd.Timedelta(days=400),
}


class BaseDataFetcher(ABC):
    """Common interface for return-oriented data fetchers."""

    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.use_cache = bool(use_cache)
        self.cache = CacheManager(cache_dir)

    def get_returns(
        self,
        start_date=None,
        end_date=None,
        candle_size: str = "monthly",
    ) -> pd.Series:
        """Return a series of simple periodic returns.

        Subclasses that do not model returns as a single series should override
        this (or leave it to raise).
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement get_returns().")

    def get_prices(self, *args, **kwargs) -> pd.Series:
        raise NotImplementedError(f"{type(self).__name__} does not expose prices.")


@dataclass
class SyfeComposition:
    """Structured composition snapshot for a Syfe model portfolio."""

    fund_name: str
    risk_level: str
    asset_allocation: Any = field(default=None)
    etf_allocation: Dict[str, float] = field(default_factory=dict)
    etf_composition: Dict[str, Any] = field(default_factory=dict)
    composition_summary: Dict[str, Any] = field(default_factory=dict)
    sectors: Dict[str, Any] = field(default_factory=dict)
    countries: Any = field(default=None)
    top_ten_holdings: Dict[str, Any] = field(default_factory=dict)
    update_date: Dict[str, Any] = field(default_factory=dict)

    def etf_allocation_frame(self) -> pd.DataFrame:
        """ETF weights as a descending DataFrame with ``symbol`` and ``weight`` columns."""
        frame = pd.DataFrame(
            sorted(self.etf_allocation.items(), key=lambda item: item[1], reverse=True),
            columns=["symbol", "weight"],
        )
        return frame.reset_index(drop=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fund_name": self.fund_name,
            "risk_level": self.risk_level,
            "asset_allocation": self.asset_allocation,
            "etf_allocation": self.etf_allocation,
            "etf_composition": self.etf_composition,
            "composition_summary": self.composition_summary,
            "sectors": self.sectors,
            "countries": self.countries,
            "top_ten_holdings": self.top_ten_holdings,
            "update_date": self.update_date,
        }


class SyfeDataFetcher(BaseDataFetcher):
    """Fetch and parse data embedded in a Syfe ``/core/<name>`` product page."""

    def __init__(
        self,
        fund_name: str,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        session: Optional[requests.Session] = None,
        timeout: int = 60,
    ) -> None:
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        if not fund_name:
            raise ValueError("fund_name must be a non-empty string.")
        self.fund_name = str(fund_name).strip()
        self.timeout = int(timeout)
        self._session = session or requests.Session()
        self.cache_key = f"syfe/{self.fund_name}/portfolio"

    def _fetch_html(self) -> str:
        url = SYFE_BASE_URL.format(name=self.fund_name)
        response = fetch_with_retries(
            url,
            headers=DEFAULT_HEADERS,
            timeout=self.timeout,
            session=self._session,
        )
        return response.text

    @staticmethod
    def _extract_portfolio_json(html: str) -> Dict[str, Any]:
        """Extract the JSON object assigned to ``portfolioDataStringified``."""
        return extract_json_after_token(html, SYFE_PORTFOLIO_TOKEN)

    def load_raw(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Return the parsed portfolio payload, using the JSON cache when possible."""
        if self.use_cache and not force_refresh:
            cached = self.cache.load(self.cache_key)
            if cached and isinstance(cached.get("data"), dict):
                return cached["data"]

        html = self._fetch_html()
        data = self._extract_portfolio_json(html)
        self.cache.save(
            self.cache_key,
            {
                "fund_name": self.fund_name,
                "fetched_at": utc_now_iso(),
                "source_url": SYFE_BASE_URL.format(name=self.fund_name),
                "data": data,
            },
        )
        return data

    @staticmethod
    def _risk_level(data: Dict[str, Any]) -> str:
        records = data.get("monthlyPastReturnData") or []
        if not records:
            raise ValueError("Syfe payload has no 'monthlyPastReturnData'.")
        levels = list((records[0].get("syfe") or {}).keys())
        if not levels:
            raise ValueError("Syfe payload is missing the risk-level key in returns data.")
        return levels[0]

    def _index_levels(self, data: Optional[Dict[str, Any]] = None) -> pd.Series:
        """Cumulative index level (base 100) for this fund, indexed by date."""
        data = data if data is not None else self.load_raw()
        risk_level = self._risk_level(data)
        points = []
        for record in data.get("monthlyPastReturnData", []):
            date_value = record.get("date")
            level_value = (record.get("syfe") or {}).get(risk_level)
            if date_value is None or level_value is None:
                continue
            points.append((pd.Timestamp(date_value), float(level_value)))
        if not points:
            raise ValueError("No usable index-level points found for this Syfe fund.")
        series = pd.Series(dict(points), dtype="float64").sort_index()
        series.name = self.fund_name
        return series

    def get_prices(
        self,
        start_date=None,
        end_date=None,
        candle_size: str = "monthly",
    ) -> pd.Series:
        """Return the cumulative index level (base 100) sliced to the date range."""
        candle = normalize_candle_size(candle_size)
        if candle_rank(candle) < candle_rank("monthly"):
            raise ValueError(
                "Syfe only publishes monthly data; candle_size must be "
                "'monthly' or coarser."
            )
        levels = self._index_levels()
        start = parse_date(start_date)
        end = parse_date(end_date)
        if start is not None:
            levels = levels[levels.index >= start]
        if end is not None:
            levels = levels[levels.index <= end]
        if candle_rank(candle) > candle_rank("monthly") and not levels.empty:
            rule = resample_rule(candle)
            levels = levels.resample(rule).last().dropna()
        return levels

    def get_returns(
        self,
        start_date=None,
        end_date=None,
        candle_size: str = "monthly",
    ) -> pd.Series:
        """Return monthly (or coarser) simple returns for the Syfe portfolio."""
        candle = normalize_candle_size(candle_size)
        if candle_rank(candle) < candle_rank("monthly"):
            raise ValueError(
                "Syfe only publishes monthly data; candle_size must be "
                "'monthly' or coarser."
            )
        levels = self._index_levels()
        returns = (levels / levels.shift(1) - 1.0).dropna()
        start = parse_date(start_date)
        end = parse_date(end_date)
        if start is not None:
            # Strictly-after start: a return dated on the start day describes the
            # period *ending* that day, i.e. it begins before the window.
            returns = returns[returns.index > start]
        if end is not None:
            returns = returns[returns.index <= end]
        if candle_rank(candle) > candle_rank("monthly") and not returns.empty:
            returns = resample_returns(returns, candle)
        returns.name = self.fund_name
        return returns

    def get_composition(self) -> SyfeComposition:
        """Return a :class:`SyfeComposition` for this fund."""
        data = self.load_raw()
        risk_level = self._risk_level(data)
        sectors_data = data.get("sectorsData") or {}
        top_ten = data.get("topTenHoldings") or {}

        return SyfeComposition(
            fund_name=self.fund_name,
            risk_level=risk_level,
            asset_allocation=(data.get("portfolioAssetAllocation") or {}).get(risk_level),
            etf_allocation=dict((data.get("etfAllocation") or {}).get(risk_level) or {}),
            etf_composition=data.get("etfComposition") or {},
            composition_summary=dict(
                (data.get("compositionSummary") or {}).get(risk_level) or {}
            ),
            sectors=sectors_data,
            countries=(data.get("countriesData") or {}).get(risk_level),
            top_ten_holdings=top_ten,
            update_date=data.get("updateDate") or {},
        )


class YFinanceDataFetcher(BaseDataFetcher):
    """Fetch price history from Yahoo Finance and derive periodic returns."""

    def __init__(
        self,
        ticker: str,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        timeout: int = 30,
    ) -> None:
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        if not ticker:
            raise ValueError("ticker must be a non-empty string.")
        self.ticker = str(ticker).strip()
        self.timeout = int(timeout)

    @staticmethod
    def _base_interval(candle: str) -> str:
        return "1h" if candle == "hourly" else "1d"

    def _cache_key(self, interval: str) -> str:
        return f"yfinance/{self.ticker}/{interval}"

    def _download(self, start: str, end: str, interval: str) -> pd.Series:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "yfinance is required for getYFinanceReturns. Install it with "
                "`pip install yfinance`."
            ) from exc

        ticker_obj = yf.Ticker(self.ticker)
        frame = ticker_obj.history(
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
        )
        if frame is None or frame.empty or "Close" not in frame.columns:
            raise ValueError(
                f"No price data returned by Yahoo Finance for {self.ticker!r} "
                f"between {start} and {end} at interval {interval!r}."
            )
        close = frame["Close"].astype("float64").sort_index()
        if getattr(close.index, "tz", None) is not None:
            close.index = close.index.tz_localize(None)
        close.name = self.ticker
        return close

    @staticmethod
    def _covers(payload: dict, need_start, need_end) -> bool:
        try:
            data_start = pd.Timestamp(payload["data_start"])
            data_end = pd.Timestamp(payload["data_end"])
        except (KeyError, TypeError, ValueError):
            return False
        tolerance = pd.Timedelta(days=5)
        if need_start is not None and data_start > need_start + tolerance:
            return False
        if need_end is not None and data_end < need_end - tolerance:
            return False
        return True

    def get_prices(
        self,
        start_date=None,
        end_date=None,
        candle_size: str = "monthly",
    ) -> pd.Series:
        """Return raw close prices at the base interval (hourly or daily)."""
        candle = normalize_candle_size(candle_size)
        interval = self._base_interval(candle)
        start = parse_date(start_date)
        end = parse_date(end_date)
        if end is None:
            end = pd.Timestamp.today().normalize()
        if start is None:
            start = (
                end - pd.Timedelta(days=700)
                if interval == "1h"
                else end - pd.Timedelta(days=365 * 30)
            )

        buffer = _LOOKBACK_BUFFER[candle]
        fetch_start = start - buffer
        fetch_end = end + pd.Timedelta(days=1)
        fetch_start_str = fetch_start.strftime("%Y-%m-%d")
        fetch_end_str = fetch_end.strftime("%Y-%m-%d")
        cache_key = self._cache_key(interval)

        if self.use_cache:
            payload = self.cache.load(cache_key)
            if payload and self._covers(payload, fetch_start, fetch_end):
                return records_to_series(payload["close"], name=self.ticker)

        close = self._download(fetch_start_str, fetch_end_str, interval)
        self.cache.save(
            cache_key,
            {
                "ticker": self.ticker,
                "interval": interval,
                "fetched_at": utc_now_iso(),
                "requested_start": fetch_start_str,
                "requested_end": fetch_end_str,
                "data_start": str(close.index.min()),
                "data_end": str(close.index.max()),
                "close": series_to_records(close),
            },
        )
        return close

    def get_returns(
        self,
        start_date=None,
        end_date=None,
        candle_size: str = "monthly",
    ) -> pd.Series:
        """Return simple returns for the ticker at the requested candle size."""
        candle = normalize_candle_size(candle_size)
        prices = self.get_prices(start_date, end_date, candle)
        if prices.empty:
            raise ValueError(f"No prices available for {self.ticker!r}.")

        rule = resample_rule(candle)
        resampled = prices.resample(rule).last().dropna()
        returns = (resampled / resampled.shift(1) - 1.0).dropna()

        start = parse_date(start_date)
        end = parse_date(end_date)
        if start is not None:
            returns = returns[returns.index > start]
        if end is not None:
            returns = returns[returns.index <= end]
        returns.name = self.ticker
        return returns


def getSyfeFundReturns(
    fund_name: str,
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> pd.Series:
    """Return periodic returns for a Syfe ``/core/<fund_name>`` portfolio.

    Parameters
    ----------
    fund_name:
        Syfe product slug, e.g. ``"equity100"``, ``"core-growth"``.
    start_date, end_date:
        Inclusive bounds (any pandas-parsable date). ``None`` means unbounded.
    candle_size:
        ``hourly``/``daily``/``weekly``/``monthly``/``quarterly``/``yearly``.
        Syfe data is monthly, so anything finer than monthly raises; coarser
        sizes are compounded from monthly returns.
    use_cache, cache_dir:
        Read/write the raw payload in ``cache_dir`` (default ``historical_data``).
    """
    fetcher = SyfeDataFetcher(fund_name, cache_dir=cache_dir, use_cache=use_cache)
    return fetcher.get_returns(start_date, end_date, candle_size)


def getSyfeFundComposition(
    fund_name: str,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> SyfeComposition:
    """Return the composition snapshot for a Syfe ``/core/<fund_name>`` portfolio."""
    fetcher = SyfeDataFetcher(fund_name, cache_dir=cache_dir, use_cache=use_cache)
    return fetcher.get_composition()


def getYFinanceReturns(
    ticker: str,
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> pd.Series:
    """Return periodic returns for a Yahoo Finance ``ticker``.

    Prices are cached per ticker/interval in ``cache_dir`` (default
    ``historical_data``); subsequent calls read the cache when it covers the
    requested range.
    """
    fetcher = YFinanceDataFetcher(ticker, cache_dir=cache_dir, use_cache=use_cache)
    return fetcher.get_returns(start_date, end_date, candle_size)

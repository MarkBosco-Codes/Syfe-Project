"""Historical allocation snapshots for Syfe model portfolios via the Wayback Machine.

The Syfe product pages embed the current portfolio composition in the
``portfolioDataStringified`` JavaScript variable. The Internet Archive's Wayback
Machine has captured these pages over time, so we can reconstruct how country,
sector, holdings and ETF allocations evolved.

``SyfeHistoricalAllocationFetcher`` discovers snapshots through the Wayback CDX
API, downloads each archived page, extracts the allocation payload, and caches
the parsed result as JSON under ``historical_data``.
"""

from __future__ import annotations

import time
import warnings
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from .fetch_data import DEFAULT_CACHE_DIR, DEFAULT_HEADERS, BaseDataFetcher, SYFE_BASE_URL
from .utils import CacheManager, extract_json_after_token, fetch_with_retries, parse_date, utc_now_iso

WAYBACK_CDX_URL = "http://web.archive.org/cdx/search/cdx"
WAYBACK_SNAPSHOT_URL = "https://web.archive.org/web/{timestamp}id_/{url}"
SYFE_PORTFOLIO_TOKEN = "portfolioDataStringified"

DATASET_KEYS = {
    "country": "name",
    "sector": "name",
    "holdings": "symbol",
    "etf": "symbol",
}


class WaybackClient(BaseDataFetcher):
    """Thin client for the Wayback Machine CDX and snapshot endpoints."""

    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        timeout: int = 90,
        request_delay: float = 0.5,
        max_retries: int = 3,
    ) -> None:
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        self.timeout = int(timeout)
        self.request_delay = float(request_delay)
        self.max_retries = int(max_retries)

    def _get(self, url: str, params: Optional[dict] = None):
        return fetch_with_retries(
            url,
            params=params,
            headers=DEFAULT_HEADERS,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def list_snapshots(
        self,
        url: str,
        start_date=None,
        end_date=None,
        force_refresh: bool = False,
    ) -> List[dict]:
        """Return archived captures of ``url`` between the given dates (CDX API)."""
        start = parse_date(start_date) or pd.Timestamp("2000-01-01")
        end = parse_date(end_date) or pd.Timestamp.today().normalize()
        start_str = start.strftime("%Y%m%d")
        end_str = end.strftime("%Y%m%d")
        slug = url.rstrip("/").split("/")[-1] or "index"
        cache_key = f"wayback/{slug}/index"

        if self.use_cache and not force_refresh:
            cached = self.cache.load(cache_key)
            if cached and cached.get("snapshots"):
                cached_from = pd.Timestamp(cached["from"])
                cached_to = pd.Timestamp(cached["to"])
                if cached_from <= start and cached_to >= end:
                    return cached["snapshots"]

        params = {
            "url": url,
            "from": start_str,
            "to": end_str,
            "output": "json",
            "filter": "statuscode:200",
            "collapse": "digest",
            "fl": "timestamp,original,statuscode,digest",
        }
        response = self._get(WAYBACK_CDX_URL, params=params)
        rows = response.json()
        if not rows:
            snapshots: List[dict] = []
        else:
            header, *data = rows
            snapshots = [dict(zip(header, row)) for row in data]

        self.cache.save(
            cache_key,
            {
                "url": url,
                "from": start_str,
                "to": end_str,
                "fetched_at": utc_now_iso(),
                "snapshots": snapshots,
            },
        )
        return snapshots

    def fetch_snapshot(self, url: str, timestamp: str) -> tuple[str, str]:
        """Download an archived snapshot, returning ``(html, final_wayback_url)``."""
        snapshot_url = WAYBACK_SNAPSHOT_URL.format(timestamp=timestamp, url=url)
        response = self._get(snapshot_url)
        time.sleep(self.request_delay)
        return response.text, response.url

    @staticmethod
    def parse_timestamp(timestamp: str) -> pd.Timestamp:
        return pd.Timestamp(datetime.strptime(timestamp, "%Y%m%d%H%M%S"))


class SyfeHistoricalAllocationFetcher:
    """Reconstruct a Syfe fund's allocation history from Wayback snapshots.

    Parameters
    ----------
    fund_name:
        Syfe product slug, e.g. ``"equity100"``.
    cache_dir:
        Directory for JSON caches (snapshot index + parsed per-snapshot allocations).
    use_cache:
        Reuse cached data instead of re-downloading.
    """

    def __init__(
        self,
        fund_name: str,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        timeout: int = 90,
        request_delay: float = 0.5,
    ) -> None:
        if not fund_name:
            raise ValueError("fund_name must be a non-empty string.")
        self.fund_name = str(fund_name).strip()
        self.url = SYFE_BASE_URL.format(name=self.fund_name)
        self.use_cache = bool(use_cache)
        self.cache = CacheManager(cache_dir)
        self.client = WaybackClient(
            cache_dir=cache_dir,
            use_cache=use_cache,
            timeout=timeout,
            request_delay=request_delay,
        )

    def _snapshot_cache_key(self, timestamp: str) -> str:
        return f"wayback/{self.fund_name}/snapshots/{timestamp}"

    @staticmethod
    def _is_real_holding(holding: dict) -> bool:
        """Exclude zero-weight and placeholder (HIDE*) holdings."""
        symbol = str(holding.get("symbol") or "").strip()
        if not symbol or symbol.upper().startswith("HIDE"):
            return False
        try:
            return float(holding.get("percentage") or 0) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _risk_level(data: Dict) -> str:
        for record in reversed(data.get("monthlyPastReturnData") or []):
            levels = list((record.get("syfe") or {}).keys())
            if levels:
                return levels[0]
        for key in ("countriesData", "sectorsData", "etfAllocation"):
            value = data.get(key)
            if isinstance(value, dict) and value:
                if key == "sectorsData":
                    portfolios = value.get("portfolios") or {}
                    if portfolios:
                        return next(iter(portfolios))
                else:
                    return next(iter(value))
        raise ValueError("Could not determine the portfolio risk level from the payload.")

    def _parse_snapshot(self, timestamp: str, html: str) -> Dict:
        data = extract_json_after_token(html, SYFE_PORTFOLIO_TOKEN)
        level = self._risk_level(data)
        sectors = ((data.get("sectorsData") or {}).get("portfolios") or {}).get(level) or []
        holdings = ((data.get("topTenHoldings") or {}).get("portfolios") or {}).get(level) or []
        holdings = [h for h in holdings if self._is_real_holding(h)]
        return {
            "timestamp": timestamp,
            "risk_level": level,
            "countries": (data.get("countriesData") or {}).get(level) or [],
            "sectors": sectors,
            "holdings": holdings,
            "etf_allocation": (data.get("etfAllocation") or {}).get(level) or {},
            "asset_allocation": (data.get("portfolioAssetAllocation") or {}).get(level) or [],
            "update_date": data.get("updateDate") or {},
        }

    def load_snapshot(self, timestamp: str, force_refresh: bool = False) -> Optional[dict]:
        """Return the parsed allocation for one snapshot (cached when possible)."""
        cache_key = self._snapshot_cache_key(timestamp)
        if self.use_cache and not force_refresh:
            cached = self.cache.load(cache_key)
            if cached and cached.get("allocation"):
                return cached["allocation"]

        try:
            html, wayback_url = self.client.fetch_snapshot(self.url, timestamp)
            allocation = self._parse_snapshot(timestamp, html)
        except Exception as exc:  # noqa: BLE001 - skip unusable snapshots
            warnings.warn(f"Skipping Wayback snapshot {timestamp}: {exc}")
            return None

        allocation["captured_at"] = self.client.parse_timestamp(timestamp).isoformat()
        allocation["wayback_url"] = wayback_url
        self.cache.save(
            cache_key,
            {"fetched_at": utc_now_iso(), "allocation": allocation},
        )
        return allocation

    def get_snapshots(
        self,
        start_date=None,
        end_date=None,
        force_refresh: bool = False,
    ) -> List[dict]:
        """Return usable snapshots (one per calendar day) within the date range."""
        raw = self.client.list_snapshots(
            self.url, start_date, end_date, force_refresh=force_refresh
        )
        start = parse_date(start_date)
        end = parse_date(end_date)

        by_day: Dict[pd.Timestamp, dict] = {}
        for snapshot in raw:
            captured = self.client.parse_timestamp(snapshot["timestamp"])
            day = captured.normalize()
            if start is not None and day < start:
                continue
            if end is not None and day > end:
                continue
            existing = by_day.get(day)
            if existing is None or snapshot["timestamp"] > existing["timestamp"]:
                by_day[day] = {
                    "timestamp": snapshot["timestamp"],
                    "date": day,
                    "original": snapshot.get("original", self.url),
                }
        return [by_day[day] for day in sorted(by_day)]

    def get_history(
        self,
        dataset: str = "country",
        start_date=None,
        end_date=None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return a tidy long DataFrame of allocation percentages over time.

        ``dataset`` is one of ``"country"``, ``"sector"``, ``"holdings"`` or ``"etf"``.
        """
        if dataset not in DATASET_KEYS:
            raise ValueError(
                f"Unknown dataset {dataset!r}. Choose from {sorted(DATASET_KEYS)}."
            )
        snaps = self.get_snapshots(start_date, end_date, force_refresh=force_refresh)
        records: List[dict] = []
        for snapshot in snaps:
            allocation = self.load_snapshot(snapshot["timestamp"], force_refresh=force_refresh)
            if allocation is None:
                continue
            date = snapshot["date"]
            if dataset in ("country", "sector"):
                items = allocation["countries"] if dataset == "country" else allocation["sectors"]
                for item in items:
                    records.append(
                        {
                            "date": date,
                            "name": item.get("name"),
                            "code": item.get("code"),
                            "percentage": item.get("percentage"),
                        }
                    )
            elif dataset == "holdings":
                for item in allocation["holdings"]:
                    if not self._is_real_holding(item):
                        continue
                    records.append(
                        {
                            "date": date,
                            "symbol": item.get("symbol"),
                            "percentage": item.get("percentage"),
                        }
                    )
            else:  # etf
                for symbol, percentage in allocation["etf_allocation"].items():
                    records.append(
                        {"date": date, "symbol": symbol, "percentage": percentage}
                    )

        columns = {
            "country": ["date", "name", "code", "percentage"],
            "sector": ["date", "name", "code", "percentage"],
            "holdings": ["date", "symbol", "percentage"],
            "etf": ["date", "symbol", "percentage"],
        }[dataset]
        frame = pd.DataFrame(records, columns=columns)
        if not frame.empty:
            frame = frame.sort_values(["date"] + [c for c in columns[1:-1]]).reset_index(drop=True)
        return frame

    def get_wide(
        self,
        dataset: str = "country",
        start_date=None,
        end_date=None,
        top_n: Optional[int] = None,
        other_label: str = "Other",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return allocation as a wide ``date x category`` percentage table.

        When ``top_n`` is set, only the ``top_n`` categories with the largest
        average weight are kept individually and the remainder is summed into
        ``other_label``.
        """
        tidy = self.get_history(
            dataset, start_date, end_date, force_refresh=force_refresh
        )
        if tidy.empty:
            return pd.DataFrame()
        key = DATASET_KEYS[dataset]
        wide = (
            tidy.pivot_table(
                index="date", columns=key, values="percentage", aggfunc="sum"
            )
            .fillna(0.0)
            .sort_index()
        )
        wide = self._merge_case_variant_columns(wide)
        if top_n is not None and wide.shape[1] > top_n:
            existing_other = (
                wide[other_label].copy() if other_label in wide.columns else None
            )
            ranked_columns = [c for c in wide.columns if c != other_label]
            order = wide[ranked_columns].mean(axis=0).sort_values(ascending=False).index
            keep = list(order[:top_n])
            remainder = wide[list(order[top_n:])].sum(axis=1)
            wide = wide[keep].copy()
            if existing_other is not None:
                wide[other_label] = existing_other.reindex(wide.index).fillna(0.0) + remainder
            else:
                wide[other_label] = remainder
        return wide

    @staticmethod
    def _merge_case_variant_columns(wide: pd.DataFrame) -> pd.DataFrame:
        """Merge columns that differ only by case/whitespace (e.g. 'Other'/'other')."""
        groups: Dict[str, List[str]] = {}
        for column in wide.columns:
            groups.setdefault(str(column).strip().lower(), []).append(column)
        if all(len(cols) == 1 for cols in groups.values()):
            return wide
        merged = {}
        for cols in groups.values():
            if len(cols) == 1:
                merged[cols[0]] = wide[cols[0]]
            else:
                merged[cols[0]] = wide[cols].sum(axis=1)
        return pd.DataFrame(merged, index=wide.index)

    def get_country_history(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_history("country", start_date, end_date, **kwargs)

    def get_sector_history(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_history("sector", start_date, end_date, **kwargs)

    def get_holdings_history(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_history("holdings", start_date, end_date, **kwargs)

    def get_country_wide(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_wide("country", start_date, end_date, **kwargs)

    def get_sector_wide(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_wide("sector", start_date, end_date, **kwargs)

    def get_holdings_wide(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_wide("holdings", start_date, end_date, **kwargs)

    def get_etf_wide(self, start_date=None, end_date=None, **kwargs) -> pd.DataFrame:
        return self.get_wide("etf", start_date, end_date, **kwargs)


def getSyfeAllocationHistory(
    fund_name: str,
    dataset: str = "country",
    start_date=None,
    end_date=None,
    top_n: Optional[int] = None,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Convenience wrapper returning a wide allocation table for a Syfe fund.

    ``dataset`` is one of ``"country"``, ``"sector"``, ``"holdings"`` or ``"etf"``.
    """
    fetcher = SyfeHistoricalAllocationFetcher(
        fund_name, cache_dir=cache_dir, use_cache=use_cache
    )
    return fetcher.get_wide(
        dataset, start_date, end_date, top_n=top_n
    )

"""Return attribution for Syfe portfolios.

This module decomposes a portfolio's periodic return into contributions from
its allocation buckets (countries or sectors).  Each bucket's return is proxied
by a liquid ETF, and the portfolio's actual weight for that bucket is applied to
the proxy return for the same period::

    contribution_i = mean_t( weight_i,t * proxy_return_i,t )

The decomposition is weight-based (Brinson-style).  Any part of the return not
explained by the buckets -- security selection, fees, currency, and differences
between the proxy and the true bucket return -- is reported as a residual.

Public API
----------
- :data:`COUNTRY_PROXIES` / :data:`SECTOR_PROXIES` -- default bucket proxies.
- :func:`load_factor_returns` -- fetch monthly proxy returns as a wide frame.
- :class:`ReturnAttribution` -- compute and summarise the decomposition.
- :func:`waterfall_figure` -- build a Plotly waterfall from the decomposition.
- :func:`getSyfeAllocationAttribution` -- convenience wrapper for a Syfe fund.
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd
import plotly.graph_objects as go

from .fetch_data import DEFAULT_CACHE_DIR, getSyfeFundReturns, getYFinanceReturns
from .historical_allocation import getSyfeAllocationHistory
from .market_registry import country_proxies, sector_proxies
from .utils import periods_per_year

#: Country bucket -> US-listed ETF proxy (derived from the market registry).
COUNTRY_PROXIES: Dict[str, Optional[str]] = country_proxies()

#: Sector bucket -> SPDR Select Sector ETF proxy.  Cash earns no return.
SECTOR_PROXIES: Dict[str, Optional[Union[str, float]]] = sector_proxies()


def _to_month_period_index(index) -> pd.PeriodIndex:
    """Coerce an index of dates into a monthly ``PeriodIndex``."""
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    return pd.DatetimeIndex(index).to_period("M")


def load_factor_returns(
    proxies: Mapping[str, Optional[Union[str, float]]],
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    cache_dir: str = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    max_retries: int = 2,
    index=None,
) -> pd.DataFrame:
    """Fetch monthly proxy returns for each bucket in ``proxies``.

    ``proxies`` maps a bucket name to either a ticker symbol, ``None``/``0``
    (a cash-like bucket with zero return), or a constant return as a float.
    Ticker returns are cached under ``cache_dir`` via :func:`getYFinanceReturns`.

    ``index`` (optional) is the target date index used to align purely
    constant buckets when no ticker series is available.
    """
    fetched: Dict[str, pd.Series] = {}
    constants: Dict[str, float] = {}

    for name, spec in proxies.items():
        if spec is None:
            constants[name] = 0.0
            continue
        if isinstance(spec, (int, float)):
            constants[name] = float(spec)
            continue

        series: Optional[pd.Series] = None
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                series = getYFinanceReturns(
                    str(spec),
                    start_date,
                    end_date,
                    candle_size,
                    use_cache=use_cache,
                    cache_dir=cache_dir,
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry then warn and skip
                last_exc = exc
                time.sleep(min(1.5 * (attempt + 1), 4.0))

        if series is None or series.empty:
            warnings.warn(
                f"Could not load proxy {spec!r} for bucket {name!r}: {last_exc}"
            )
            continue

        series = series.copy()
        series.index = _to_month_period_index(series.index)
        series = series[~series.index.duplicated(keep="last")]
        series.name = name
        fetched[name] = series

    if fetched:
        frame = pd.DataFrame(fetched)
    elif constants:
        if index is not None:
            frame = pd.DataFrame(index=pd.Index(index))
        else:
            start = pd.Timestamp(start_date) if start_date is not None else None
            end = pd.Timestamp(end_date) if end_date is not None else None
            if start is None and end is None:
                frame = pd.DataFrame(
                    index=pd.DatetimeIndex([pd.Timestamp.today().normalize()])
                )
            else:
                start = start or end
                end = end or start
                frame = pd.DataFrame(index=pd.date_range(start, end, freq="ME"))
    else:
        raise ValueError(
            "No factor return series could be loaded for the supplied proxies."
        )

    for name, value in constants.items():
        frame[name] = value
    return frame.sort_index()


class ReturnAttribution:
    """Weight-based return decomposition for a set of allocation buckets.

    Parameters
    ----------
    portfolio_returns:
        Periodic simple returns of the portfolio.
    weights:
        Wide allocation table (index = dates, columns = buckets, values = %).
    factor_returns:
        Wide table of proxy returns (index = dates, columns = buckets).
    periods_per_year:
        Scaling factor used to annualise average contributions (default 12).
    weight_shift:
        When ``True`` (default) each period's return uses the allocation in force
        at the *start* of that period (the previous period-end mix).
    """

    def __init__(
        self,
        portfolio_returns,
        weights,
        factor_returns,
        periods_per_year: float = 12.0,
        weight_shift: bool = True,
    ) -> None:
        self.periods_per_year = float(periods_per_year)
        self.weight_shift = bool(weight_shift)

        self.portfolio_returns = self._prepare_portfolio(portfolio_returns)
        target = self.portfolio_returns.index
        self.weights = self._prepare_weights(weights, target)
        self.factor_returns = self._prepare_factors(factor_returns, target)

        categories = [c for c in self.weights.columns if c in self.factor_returns.columns]
        self.unmatched_weights = [
            c for c in self.weights.columns if c not in self.factor_returns.columns
        ]
        if not categories:
            raise ValueError(
                "No overlapping buckets between the weights and factor returns."
            )

        w = self.weights[categories].reindex(target).ffill().bfill().fillna(0.0)
        r = self.factor_returns[categories].reindex(target).ffill().bfill().fillna(0.0)
        p = self.portfolio_returns.reindex(target)

        contributions = (w * r).mean() * self.periods_per_year * 100.0
        self._contributions = contributions.sort_values(ascending=False)
        self._avg_weights = (w.mean() * 100.0).reindex(self._contributions.index)
        self._total = float(p.mean() * self.periods_per_year * 100.0)
        self._residual = self._total - float(self._contributions.sum())
        self._n_periods = int(len(target))
        self._compounded_return = float((1.0 + p).prod() - 1.0)

    @staticmethod
    def _prepare_portfolio(portfolio_returns) -> pd.Series:
        series = pd.Series(portfolio_returns).dropna().astype(float).sort_index()
        series.index = _to_month_period_index(series.index)
        return series[~series.index.duplicated(keep="last")]

    def _prepare_weights(self, weights, target: pd.PeriodIndex) -> pd.DataFrame:
        frame = pd.DataFrame(weights).copy().astype(float) / 100.0
        frame.index = _to_month_period_index(frame.index)
        frame = frame.groupby(level=0).last()

        full = pd.period_range(target.min(), target.max(), freq="M")
        frame = frame.reindex(full).ffill().bfill()
        if self.weight_shift:
            frame = frame.shift(1).bfill()
        return frame.reindex(target).ffill().bfill().fillna(0.0)

    @staticmethod
    def _prepare_factors(factor_returns, target: pd.PeriodIndex) -> pd.DataFrame:
        frame = pd.DataFrame(factor_returns).copy().astype(float).sort_index()
        frame.index = _to_month_period_index(frame.index)
        frame = frame[~frame.index.duplicated(keep="last")]
        frame = frame.reindex(target).ffill().bfill()
        return frame.fillna(0.0)

    def summary(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """Return per-bucket average weight, annualised return and contribution.

        Weights are average allocation percentages. Annualised return is the
        bucket's own compounded proxy/index return over the window (in %).
        Contribution is the annualised weight-adjusted contribution to portfolio
        return (in % p.a.). When ``top_n`` is set, the smallest buckets are
        summed into an ``"Other (rest)"`` row.
        """
        bucket_annualised = (
            (1.0 + self.factor_returns[self._contributions.index]).prod()
            ** (self.periods_per_year / max(self._n_periods, 1))
            - 1.0
        ) * 100.0
        frame = pd.DataFrame(
            {
                "avg_weight_pct": self._avg_weights,
                "annualised_return_pct": bucket_annualised,
                "contribution_pct_pa": self._contributions,
            }
        ).sort_values("contribution_pct_pa", ascending=False)

        if top_n is not None and 0 < top_n < len(frame):
            head = frame.iloc[:top_n].copy()
            tail = frame.iloc[top_n:]
            tail_avg_weight = tail["avg_weight_pct"].sum()
            tail_contribution = tail["contribution_pct_pa"].sum()
            if tail_avg_weight != 0:
                tail_ann = tail_contribution / (tail_avg_weight / 100.0)
            else:
                tail_ann = float("nan")
            grouped = pd.DataFrame(
                {
                    "avg_weight_pct": [tail_avg_weight],
                    "annualised_return_pct": [tail_ann],
                    "contribution_pct_pa": [tail_contribution],
                },
                index=["Other (rest)"],
            )
            frame = pd.concat([head, grouped])
        return frame

    def waterfall_data(
        self, top_n: Optional[int] = None
    ) -> Tuple[List[str], List[float], List[str]]:
        """Return ``(labels, values, measures)`` ready for :func:`waterfall_figure`."""
        frame = self.summary(top_n=top_n)
        labels = list(frame.index) + ["Residual", "Total"]
        values = [float(v) for v in frame["contribution_pct_pa"]] + [
            float(self._residual),
            float(self._total),
        ]
        measures = ["relative"] * len(frame) + ["relative", "total"]
        return labels, values, measures

    @property
    def contributions(self) -> pd.Series:
        """Annualised contribution (in %) per bucket, sorted descending."""
        return self._contributions

    @property
    def avg_weights(self) -> pd.Series:
        """Average allocation weight (in %) per bucket."""
        return self._avg_weights

    @property
    def residual(self) -> float:
        """Annualised return (in %) not explained by the buckets."""
        return self._residual

    @property
    def total(self) -> float:
        """Annualised average portfolio return (in %)."""
        return self._total

    @property
    def compounded_return(self) -> float:
        """Compounded (cumulative) portfolio return over the window, as a fraction."""
        return self._compounded_return

    @property
    def n_periods(self) -> int:
        """Number of periods used in the decomposition."""
        return self._n_periods


def waterfall_figure(
    labels: Sequence[str],
    values: Sequence[float],
    measures: Sequence[str],
    title: str = "Return attribution",
    yaxis_title: str = "Annualised contribution (% p.a.)",
    height: int = 560,
) -> go.Figure:
    """Build an interactive Plotly waterfall from decomposition output."""
    text = [
        f"{value:+.2f}%" if measure == "relative" else f"{value:.2f}%"
        for value, measure in zip(values, measures)
    ]
    figure = go.Figure(
        go.Waterfall(
            measure=list(measures),
            x=list(labels),
            y=list(values),
            text=text,
            textposition="outside",
            connector={"line": {"color": "rgba(120, 120, 120, 0.4)"}},
            increasing={"marker": {"color": "#2E9E5B"}},
            decreasing={"marker": {"color": "#D64545"}},
            totals={"marker": {"color": "#2F4B7C"}},
        )
    )
    figure.update_layout(
        title=title,
        yaxis_title=yaxis_title,
        xaxis_title="",
        height=height,
        showlegend=False,
        margin=dict(l=60, r=20, t=60, b=140),
        yaxis=dict(ticksuffix="%"),
    )
    figure.update_xaxes(tickangle=-35)
    return figure


def getSyfeAllocationAttribution(
    fund_name: str,
    dataset: str = "country",
    start_date=None,
    end_date=None,
    proxies: Optional[Mapping[str, Optional[Union[str, float]]]] = None,
    source: str = "etf",
    candle_size: str = "monthly",
    cache_dir: str = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    weight_shift: bool = True,
    force_refresh: bool = False,
) -> ReturnAttribution:
    """Compute a weight-based attribution for a Syfe fund.

    ``dataset`` must be ``"country"`` or ``"sector"``.  ``source`` selects the
    bucket-return source: ``"etf"`` (default) uses US-listed ETF proxies;
    ``"msci"`` uses MSCI country/sector total-return indices.
    """
    if dataset not in ("country", "sector"):
        raise ValueError(
            "dataset must be 'country' or 'sector', or pass explicit proxies."
        )

    portfolio_returns = getSyfeFundReturns(
        fund_name,
        start_date,
        end_date,
        candle_size=candle_size,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )

    if source == "msci":
        from .msci import getMSCICountryReturns, getMSCISectorReturns

        if dataset == "country":
            factors = getMSCICountryReturns(
                start_date,
                end_date,
                use_cache=use_cache,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
            )
        else:
            factors = getMSCISectorReturns(
                start_date,
                end_date,
                use_cache=use_cache,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
            )
        if factors.empty:
            raise ValueError(f"No MSCI factor returns available for {dataset!r}.")
    else:
        if proxies is None:
            proxies = COUNTRY_PROXIES if dataset == "country" else SECTOR_PROXIES
        factors = load_factor_returns(
            proxies,
            start_date,
            end_date,
            candle_size=candle_size,
            cache_dir=cache_dir,
            use_cache=use_cache and not force_refresh,
            index=portfolio_returns.index,
        )

    weights = getSyfeAllocationHistory(
        fund_name,
        dataset,
        start_date,
        end_date,
        top_n=None,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    if weights.empty:
        raise ValueError(
            f"No allocation history returned for {fund_name!r} / {dataset!r}."
        )

    return ReturnAttribution(
        portfolio_returns,
        weights,
        factors,
        periods_per_year=periods_per_year(candle_size),
        weight_shift=weight_shift,
    )

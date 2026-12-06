"""Compact risk-factor helpers for the ``Risk_waterfalls`` notebook.

A target may be a Syfe portfolio slug (e.g. ``"equity100"``) or any Yahoo
Finance ticker (e.g. ``"VOO"``).  For Syfe targets the country and sector analysis uses
the actual country/sector allocation history; for tickers it uses rolling
exposures to broad region ETFs as a compact country/region proxy.

Public API
----------
- :data:`REGION_PROXIES` -- compact country/region factor proxies.
- :func:`infer_target_type` -- decide whether a target is Syfe or a ticker.
- :func:`get_target_returns` -- monthly returns for either target type.
- :func:`get_region_factor_returns` -- excess region returns + risk-free.
- :func:`stacked_area_figure` -- allocation-over-time area chart.
- :func:`line_exposures_figure` -- rolling factor-exposure line chart.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
import plotly.graph_objects as go

from .factors import getFamaFrenchDeveloped5Factors
from .fetch_data import (
    DEFAULT_CACHE_DIR,
    getSyfeFundReturns,
    getYFinanceReturns,
)
from .market_registry import REGION_PROXIES

#: Lower-case slugs that should be treated as Syfe portfolios.
KNOWN_SYFE_SLUGS = {
    "equity100",
    "core-growth",
    "core-balanced",
    "core-defensive",
    "cash",
    "reits",
    "gold",
}


def infer_target_type(target: str, target_type: str = "auto") -> str:
    """Return ``"syfe"`` or ``"ticker"`` for ``target``.

    ``target_type`` may be ``"syfe"``/``"ticker"`` to force a choice; ``"auto"``
    treats known slugs and lower-case names as Syfe, and upper-case/dotted names
    as tickers.
    """
    if target_type in ("syfe", "ticker"):
        return target_type
    name = str(target).strip()
    if name.lower() in KNOWN_SYFE_SLUGS:
        return "syfe"
    if "." in name or name.isupper():
        return "ticker"
    return "syfe"


def get_target_returns(
    target: str,
    target_type: str,
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    cache_dir: str = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.Series:
    """Return monthly returns for a Syfe portfolio or a Yahoo Finance ticker."""
    if target_type == "syfe":
        return getSyfeFundReturns(
            target,
            start_date,
            end_date,
            candle_size,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
    return getYFinanceReturns(
        target,
        start_date,
        end_date,
        candle_size,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )


def get_region_factor_returns(
    start_date=None,
    end_date=None,
    candle_size: str = "monthly",
    cache_dir: str = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return excess region-ETF returns plus the risk-free rate.

    Columns are the :data:`REGION_PROXIES` keys (as excess returns) and ``RF``.
    The excess construction mirrors the Fama/French market factor, so the
    waterfall can add a separate risk-free bar to reach the total return.
    """
    series = {}
    for name, ticker in REGION_PROXIES.items():
        series[name] = getYFinanceReturns(
            ticker,
            start_date,
            end_date,
            candle_size,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
    frame = pd.DataFrame(series)

    risk_free = getFamaFrenchDeveloped5Factors(
        start_date, end_date, use_cache=use_cache, cache_dir=cache_dir
    )["RF"]
    frame = frame.join(risk_free.rename("RF"), how="inner").dropna()
    for name in REGION_PROXIES:
        frame[name] = frame[name] - frame["RF"]
    return frame


def stacked_area_figure(
    wide: pd.DataFrame,
    title: str,
    y_title: str = "Weight (%)",
    end_date=None,
    height: int = 520,
    sort_by_mean: bool = True,
) -> go.Figure:
    """Build an interactive stacked-area allocation chart.

    When ``sort_by_mean`` is true, bands are ordered by average weight from
    largest to smallest (the largest sits at the bottom because Plotly stacks
    traces in insertion order). ``Other`` and ``Cash and/or Derivatives`` are
    kept last (on top).
    """
    columns = list(wide.columns)
    if sort_by_mean and columns:
        pinned = [c for c in ("Other", "Cash and/or Derivatives") if c in columns]
        ranked = [c for c in columns if c not in pinned]
        order = wide[ranked].mean(axis=0).sort_values(ascending=False).index
        columns = list(order) + pinned

    figure = go.Figure()
    for column in columns:
        figure.add_trace(
            go.Scatter(
                x=wide.index,
                y=wide[column].values,
                name=str(column),
                mode="lines",
                stackgroup="one",
                line=dict(width=0.6),
                hovertemplate=(
                    "%{x|%d %b %Y}<br>%{y:.2f}%<extra>" + str(column) + "</extra>"
                ),
            )
        )
    figure.update_layout(
        title=title,
        yaxis_title=y_title,
        xaxis_title="Snapshot date",
        hovermode="x unified",
        height=height,
        legend=dict(title="", orientation="v", x=1.01, y=1),
        margin=dict(l=60, r=20, t=60, b=40),
    )
    if end_date is not None:
        figure.update_xaxes(range=[wide.index.min(), end_date])
    return figure


def line_exposures_figure(
    exposures: pd.DataFrame,
    title: str,
    y_title: str = "Exposure (beta)",
    x_range: Optional[Tuple] = None,
    height: int = 520,
) -> go.Figure:
    """Build an interactive rolling-exposure line chart."""
    if isinstance(exposures.index, pd.PeriodIndex):
        x = exposures.index.to_timestamp(how="end")
    else:
        x = exposures.index

    figure = go.Figure()
    for column in exposures.columns:
        figure.add_trace(
            go.Scatter(
                x=x,
                y=exposures[column].values,
                name=str(column),
                mode="lines",
                line=dict(width=2),
                hovertemplate=(
                    "%{x|%b %Y}<br>beta %{y:.3f}<extra>" + str(column) + "</extra>"
                ),
            )
        )
    figure.add_hline(y=0, line_dash="dot", line_color="rgba(120, 120, 120, 0.6)")
    figure.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title=y_title,
        hovermode="x unified",
        height=height,
        legend=dict(title="", orientation="h", y=-0.2, x=0),
        margin=dict(l=60, r=20, t=60, b=80),
    )
    if x_range is not None:
        figure.update_xaxes(range=list(x_range))
    return figure

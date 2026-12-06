"""Performance and risk analytics for return series.

``PortfolioAnalytics`` is intentionally agnostic about the data source: feed it
any periodic return series (and optionally a benchmark) and it computes the
common performance/risk statistics used across investment projects.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .utils import normalize_candle_size, periods_per_year


class PortfolioAnalytics:
    """Compute return, risk and relative (benchmark) statistics.

    Parameters
    ----------
    returns:
        Periodic simple returns (e.g. 0.01 == +1%) indexed by period end.
    benchmark_returns:
        Optional benchmark returns used for tracking error and beta. Periods
        are aligned on their intersection.
    candle_size:
        Frequency of ``returns`` (``"hourly"``, ``"daily"``, ``"weekly"``,
        ``"monthly"``, ``"quarterly"``, ``"yearly"``).
    risk_free_rate:
        Annualised risk-free rate. Reserved for future use (e.g. Sharpe).
    """

    def __init__(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        candle_size: str = "monthly",
        risk_free_rate: float = 0.0,
    ) -> None:
        self.candle_size = normalize_candle_size(candle_size)
        self.risk_free_rate = float(risk_free_rate)
        self.periods_per_year = periods_per_year(self.candle_size)
        self.returns = self._clean(returns, "asset")
        self.benchmark_returns = (
            self._clean(benchmark_returns, "benchmark")
            if benchmark_returns is not None
            else None
        )

    @staticmethod
    def _clean(series: pd.Series, name: str) -> pd.Series:
        if not isinstance(series, pd.Series):
            raise TypeError(f"{name} returns must be a pandas Series.")
        cleaned = series.astype("float64").dropna().sort_index()
        cleaned.name = name
        return cleaned

    def _aligned(self) -> pd.DataFrame:
        if self.benchmark_returns is None:
            raise ValueError("A benchmark return series is required for this statistic.")
        frame = pd.concat(
            [self.returns.rename("asset"), self.benchmark_returns.rename("benchmark")],
            axis=1,
            join="inner",
        ).dropna()
        if frame.empty:
            raise ValueError("No overlapping periods between asset and benchmark returns.")
        return frame

    def annualised_return(self) -> float:
        """Geometric annualised return."""
        returns = self.returns.dropna()
        if returns.empty:
            return float("nan")
        growth = float((1.0 + returns).prod())
        years = len(returns) / self.periods_per_year
        if years <= 0:
            return float("nan")
        return growth ** (1.0 / years) - 1.0

    def cumulative_return(self) -> float:
        """Total compounded return over the full period."""
        returns = self.returns.dropna()
        if returns.empty:
            return float("nan")
        return float((1.0 + returns).prod() - 1.0)

    def volatility(self) -> float:
        """Annualised standard deviation of returns."""
        returns = self.returns.dropna()
        if len(returns) < 2:
            return float("nan")
        return float(returns.std(ddof=1) * np.sqrt(self.periods_per_year))

    def cumulative_series(self) -> pd.Series:
        """Growth of 1 unit of capital."""
        return (1.0 + self.returns).cumprod()

    def drawdown_series(self) -> pd.Series:
        """Drawdown at each period (negative percentages)."""
        growth = self.cumulative_series()
        running_peak = growth.cummax().clip(lower=1.0)
        return growth / running_peak - 1.0

    def max_drawdown(self) -> float:
        """Maximum peak-to-trough drawdown (returned as a negative number)."""
        drawdown = self.drawdown_series()
        if drawdown.empty:
            return float("nan")
        return float(drawdown.min())

    def tracking_error(self) -> float:
        """Annualised standard deviation of excess returns vs the benchmark."""
        frame = self._aligned()
        excess = frame["asset"] - frame["benchmark"]
        if len(excess) < 2:
            return float("nan")
        return float(excess.std(ddof=1) * np.sqrt(self.periods_per_year))

    def beta(self) -> float:
        """Market beta: cov(asset, benchmark) / var(benchmark)."""
        frame = self._aligned()
        variance = frame["benchmark"].var(ddof=1)
        if variance == 0 or np.isnan(variance):
            return float("nan")
        covariance = frame["asset"].cov(frame["benchmark"])
        return float(covariance / variance)

    def correlation(self) -> float:
        """Correlation between asset and benchmark returns."""
        frame = self._aligned()
        return float(frame["asset"].corr(frame["benchmark"]))

    def summary(self, include_relative: bool = True) -> pd.Series:
        """Return the headline statistics as a labelled Series."""
        stats: Dict[str, float] = {
            "annualised_return": self.annualised_return(),
            "cumulative_return": self.cumulative_return(),
            "annualised_volatility": self.volatility(),
            "max_drawdown": self.max_drawdown(),
        }
        if include_relative and self.benchmark_returns is not None:
            stats["annualised_tracking_error"] = self.tracking_error()
            stats["beta"] = self.beta()
            stats["correlation"] = self.correlation()
        stats["observations"] = float(len(self.returns))
        stats["candle_size"] = self.candle_size
        return pd.Series(stats)

    def summary_frame(self, include_relative: bool = True) -> pd.DataFrame:
        """The summary as a single-column DataFrame (notebook friendly)."""
        return self.summary(include_relative=include_relative).to_frame("value")

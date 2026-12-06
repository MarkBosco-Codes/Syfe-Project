"""Fama/French factor analysis for Syfe portfolios.

This module downloads the **Fama/French 5 Factors for Developed Markets** dataset
from the Kenneth R. French Data Library and regresses a portfolio's excess return
on the five factors (Mkt-RF, SMB, HML, RMW, CMA).  It supports:

- full-period OLS exposures (alpha, betas, t-stats, R-squared);
- rolling exposures over time;
- an additive contribution decomposition for a waterfall chart.

The developed-markets dataset covers 23 developed markets (including the US,
Europe, Japan, Singapore and Hong Kong), is denominated in USD, and includes
dividends and capital gains.  Emerging markets are not covered.

Public API
----------
- :data:`DEVELOPED_5_FACTORS_URL` -- source zip for the developed 5-factor data.
- :data:`FACTOR_COLUMNS` -- the five factor names.
- :class:`FamaFrenchDataFetcher` -- download/parse/cache the factor data.
- :func:`getFamaFrenchDeveloped5Factors` -- convenience wrapper.
- :class:`FactorAnalysis` -- regressions, rolling exposures and attribution.
"""

from __future__ import annotations

import io
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .fetch_data import DEFAULT_CACHE_DIR, DEFAULT_HEADERS, BaseDataFetcher
from .utils import fetch_with_retries, parse_date, utc_now_iso

FRENCH_DATA_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DEVELOPED_5_FACTORS_URL = FRENCH_DATA_BASE + "Developed_5_Factors_CSV.zip"
FACTOR_COLUMNS: List[str] = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
RISK_FREE_COLUMN = "RF"
_CACHE_KEY = "fama_french/developed_5_factors"


def _to_month_period_index(index) -> pd.PeriodIndex:
    """Coerce an index of dates into a monthly ``PeriodIndex``."""
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    return pd.DatetimeIndex(index).to_period("M")


def _to_month_period(value) -> Optional[pd.Period]:
    """Coerce a single date-like value into a monthly ``Period``."""
    if value is None:
        return None
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    return pd.Timestamp(value).to_period("M")


class FamaFrenchDataFetcher(BaseDataFetcher):
    """Download and parse the Fama/French Developed 5 Factors dataset.

    The raw CSV text (small, ~7 KB) is cached as JSON under ``cache_dir`` so the
    data can be reused without re-downloading.
    """

    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)

    def _download(self) -> str:
        """Download the factor zip and return the decoded CSV text."""
        response = fetch_with_retries(
            DEVELOPED_5_FACTORS_URL,
            headers=DEFAULT_HEADERS,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]
            if not names:
                raise ValueError(
                    "No CSV file found in the Fama/French zip archive."
                )
            return (
                archive.open(names[0])
                .read()
                .decode("utf-8", errors="replace")
            )

    @staticmethod
    def _parse_monthly_csv(csv_text: str) -> pd.DataFrame:
        """Parse the first (monthly) block of the factor CSV into decimals."""
        lines = csv_text.splitlines()
        header_idx: Optional[int] = None
        for i, line in enumerate(lines):
            if "Mkt-RF" in line and "RF" in line:
                header_idx = i
                break
        if header_idx is None:
            raise ValueError("Could not find the Fama/French factor header row.")

        header = [c.strip() for c in lines[header_idx].strip().strip(",").split(",")]
        if header and header[0].lower() in ("date", "dt", "yyyymm"):
            header = header[1:]
        expected = len(header)

        dates: List[str] = []
        rows: List[List[float]] = []
        for line in lines[header_idx + 1:]:
            stripped = line.strip()
            if not stripped:
                if rows:
                    break
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) != expected + 1:
                break
            token = parts[0]
            if len(token) != 6 or not token.isdigit():
                break
            dates.append(token)
            rows.append([float(value) for value in parts[1:]])

        if not rows:
            raise ValueError("No monthly factor rows found in the dataset.")

        frame = pd.DataFrame(rows, columns=header, dtype="float64")
        frame.index = pd.to_datetime(dates, format="%Y%m") + pd.offsets.MonthEnd(0)
        frame.index.name = "Date"
        frame = frame.replace(-99.99, np.nan) / 100.0
        return frame

    def load(self, force_refresh: bool = False) -> pd.DataFrame:
        """Return the full monthly factor history as a decimal-return frame."""
        if self.use_cache and not force_refresh:
            payload = self.cache.load(_CACHE_KEY)
            if payload and payload.get("csv"):
                return self._parse_monthly_csv(payload["csv"])

        csv_text = self._download()
        frame = self._parse_monthly_csv(csv_text)
        self.cache.save(
            _CACHE_KEY,
            {
                "source_url": DEVELOPED_5_FACTORS_URL,
                "fetched_at": utc_now_iso(),
                "data_start": str(frame.index.min()),
                "data_end": str(frame.index.max()),
                "csv": csv_text,
            },
        )
        return frame

    def get_factors(
        self,
        start_date=None,
        end_date=None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return monthly factor returns (decimals) within the requested range."""
        frame = self.load(force_refresh=force_refresh)
        start = parse_date(start_date)
        end = parse_date(end_date)
        if start is not None:
            frame = frame[frame.index >= start]
        if end is not None:
            frame = frame[frame.index <= end]
        return frame


def getFamaFrenchDeveloped5Factors(
    start_date=None,
    end_date=None,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return monthly Fama/French Developed 5 Factors (decimal returns)."""
    fetcher = FamaFrenchDataFetcher(cache_dir=cache_dir, use_cache=use_cache)
    return fetcher.get_factors(
        start_date, end_date, force_refresh=force_refresh
    )


class FactorAnalysis:
    """Fama/French 5-factor analysis for a portfolio return series.

    Parameters
    ----------
    portfolio_returns:
        Monthly simple returns of the portfolio (decimals).
    factors:
        Wide frame containing ``Mkt-RF, SMB, HML, RMW, CMA`` and ``RF``.
    analysis_start, analysis_end:
        Bounds of the window used for the full-period regression and the
        contributions.  The input series may extend further back (warm-up) so
        that rolling exposures exist for the whole analysis window.
    periods_per_year:
        Annualisation factor for contributions (default 12).
    """

    def __init__(
        self,
        portfolio_returns,
        factors,
        analysis_start=None,
        analysis_end=None,
        factor_columns: Optional[Sequence[str]] = None,
        risk_free_column: str = RISK_FREE_COLUMN,
        periods_per_year: float = 12.0,
    ) -> None:
        self.factor_columns = list(factor_columns or FACTOR_COLUMNS)
        self.risk_free_column = risk_free_column
        self.periods_per_year = float(periods_per_year)

        portfolio = self._prepare_portfolio(portfolio_returns)
        factor_frame = self._prepare_factors(factors)

        data = pd.concat(
            [portfolio.rename("portfolio"), factor_frame], axis=1, join="inner"
        ).dropna()
        if data.empty:
            raise ValueError("No overlapping months between returns and factors.")
        self.data = data.sort_index()

        self.analysis_start = _to_month_period(analysis_start) or self.data.index.min()
        self.analysis_end = _to_month_period(analysis_end) or self.data.index.max()
        self.analysis_data = self.data.loc[
            (self.data.index >= self.analysis_start)
            & (self.data.index <= self.analysis_end)
        ]
        if self.analysis_data.empty:
            raise ValueError("The analysis window contains no overlapping months.")

    def _prepare_portfolio(self, portfolio_returns) -> pd.Series:
        series = pd.Series(portfolio_returns).dropna().astype(float).sort_index()
        series.index = _to_month_period_index(series.index)
        return series[~series.index.duplicated(keep="last")]

    def _prepare_factors(self, factors) -> pd.DataFrame:
        frame = pd.DataFrame(factors).copy().astype(float).sort_index()
        frame.index = _to_month_period_index(frame.index)
        frame = frame[~frame.index.duplicated(keep="last")]
        frame = frame.replace(-99.99, np.nan)
        needed = [
            c for c in self.factor_columns + [self.risk_free_column] if c in frame
        ]
        missing = [c for c in self.factor_columns if c not in frame]
        if missing:
            raise ValueError(f"Missing factor columns: {missing}")
        return frame[needed]

    @staticmethod
    def _ols(
        y: np.ndarray, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, int]:
        params, *_ = np.linalg.lstsq(x, y, rcond=None)
        residuals = y - x @ params
        ss_res = float(residuals @ residuals)
        centered = y - y.mean()
        ss_tot = float(centered @ centered)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        n, k = x.shape
        dof = n - k
        if dof > 0:
            sigma2 = ss_res / dof
            try:
                covariance = sigma2 * np.linalg.inv(x.T @ x)
                std_error = np.sqrt(np.diag(covariance))
            except np.linalg.LinAlgError:
                std_error = np.full(k, np.nan)
        else:
            std_error = np.full(k, np.nan)

        t_stats = np.divide(
            params,
            std_error,
            out=np.full_like(params, np.nan),
            where=std_error > 0,
        )
        return params, residuals, r_squared, std_error, t_stats, n

    def _design_matrix(self, data: pd.DataFrame) -> np.ndarray:
        columns = [np.ones(len(data), dtype="float64")]
        columns += [
            data[c].to_numpy(dtype="float64") for c in self.factor_columns
        ]
        return np.column_stack(columns)

    def _excess(self, data: pd.DataFrame) -> np.ndarray:
        return (
            data["portfolio"] - data[self.risk_free_column]
        ).to_numpy(dtype="float64")

    def regression(self) -> Dict[str, object]:
        """Fit the full-period FF5 regression on the analysis window."""
        data = self.analysis_data
        y = self._excess(data)
        x = self._design_matrix(data)
        params, residuals, r_squared, std_error, t_stats, n = self._ols(y, x)

        names = ["Alpha"] + self.factor_columns
        table = pd.DataFrame(
            {
                "coefficient": params,
                "std_error": std_error,
                "t_stat": t_stats,
            },
            index=names,
        )
        return {
            "table": table,
            "alpha": float(params[0]),
            "betas": pd.Series(params[1:], index=self.factor_columns),
            "r_squared": float(r_squared),
            "n": int(n),
            "residuals": pd.Series(residuals, index=data.index),
        }

    def rolling_exposures(self, window: int = 18) -> pd.DataFrame:
        """Return rolling factor betas, shown only inside the analysis window."""
        window = int(window)
        if window < 2:
            raise ValueError("window must be at least 2 months.")
        data = self.data
        y = self._excess(data)
        x = self._design_matrix(data)
        index = data.index

        rows: Dict[pd.Period, np.ndarray] = {}
        for end in range(window - 1, len(data)):
            stamp = index[end]
            if stamp < self.analysis_start or stamp > self.analysis_end:
                continue
            left = end - window + 1
            params, *_ = np.linalg.lstsq(
                x[left:end + 1], y[left:end + 1], rcond=None
            )
            rows[stamp] = params[1:]

        frame = pd.DataFrame.from_dict(
            rows, orient="index", columns=self.factor_columns
        ).sort_index()
        frame.index.name = "Date"
        return frame

    def contribution_summary(self) -> Dict[str, object]:
        """Annualised RF, alpha and factor contributions to average return."""
        regression = self.regression()
        data = self.analysis_data
        scale = self.periods_per_year * 100.0

        mean_factors = data[self.factor_columns].mean()
        betas = regression["betas"]
        contributions = betas * mean_factors * scale

        factors = pd.DataFrame(
            {
                "mean_factor": mean_factors,
                "beta": betas,
                "contribution": contributions,
            }
        )

        risk_free = float(data[self.risk_free_column].mean() * scale)
        alpha = float(regression["alpha"] * scale)
        total = float(data["portfolio"].mean() * scale)
        residual = total - risk_free - alpha - float(contributions.sum())

        return {
            "risk_free": risk_free,
            "alpha": alpha,
            "factors": factors,
            "residual": residual,
            "total": total,
            "r_squared": regression["r_squared"],
            "n": regression["n"],
        }

    def waterfall_data(self) -> Tuple[List[str], List[float], List[str]]:
        """Return ``(labels, values, measures)`` for a contribution waterfall."""
        summary = self.contribution_summary()
        labels = ["Risk-free", "Alpha"] + self.factor_columns + ["Residual", "Total"]
        values = (
            [summary["risk_free"], summary["alpha"]]
            + [float(v) for v in summary["factors"]["contribution"]]
            + [summary["residual"], summary["total"]]
        )
        measures = ["relative"] * (len(labels) - 1) + ["total"]
        return labels, values, measures

    @property
    def n_periods(self) -> int:
        """Number of months in the analysis window."""
        return int(len(self.analysis_data))

# Syfe Portfolio Analytics
## Mark Bosco 2026

This notebook summarises performance, risk, and factor exposures for **Syfe Equity100** vs **ACWI** (Sep 2023 - Sep 2026). It consolidates the analysis from  Country and Sector factors and Fama/French Style factors, and concludes with a summary and next steps for a retail client.

Full code: [GitHub](https://github.com/MarkBosco-Codes/Syfe-Project)


Submission Appendix: [Google Docs](https://docs.google.com/document/d/14968HPXjGHL6qgtX55Yt6qgMiNKtOom4BmZcPBuubtc/edit?usp=sharing)

## Capabilities

- **Portfolio data ingestion** (`syfe_portfolio_utils/fetch_data.py`): Syfe
  portfolio returns and composition, plus Yahoo Finance price/return series for
  ETFs and indices.
- **Historical allocation reconstruction**
  (`syfe_portfolio_utils/historical_allocation.py`): country, sector, holdings
  and ETF weights over time from Wayback Machine snapshots of Syfe pages.
- **Style-factor analysis** (`syfe_portfolio_utils/factors.py`): Fama/French 5
  Factors (Developed Markets) regressions, full-period OLS exposures with
  t-stats/p-values, rolling betas, and a contribution waterfall.
- **Country and Sector factor attribution**
  (`syfe_portfolio_utils/attribution.py`, `msci.py`): weight-based
  (Brinson-style) decomposition using either US-listed ETF proxies or MSCI
  country/sector total-return indices.
- **Market registry** (`market_registry.py`): single source of truth mapping
  each country/sector bucket to its ETF proxy and MSCI index code.
- **Performance analytics** (`performance.py`): annualised return and
  volatility, maximum drawdown, tracking error, beta and correlation versus a
  benchmark.
- **Plotly figures** (`risk.py`, `attribution.py`): stacked-area allocation
  charts, rolling-exposure lines and return waterfalls.
- **Notebook reports**: `final_submission.ipynb` at the root and supporting
  analysis notebooks under `testing_notebooks/`.

## Repository structure

```text
.
|-- final_submission.ipynb
|-- data_summary.md
|-- requirements.txt
|-- .gitignore
|-- syfe_portfolio_utils/
|   |-- __init__.py
|   |-- attribution.py
|   |-- factors.py
|   |-- fetch_data.py
|   |-- historical_allocation.py
|   |-- market_registry.py
|   |-- msci.py
|   |-- performance.py
|   |-- risk.py
|   `-- utils.py
|-- testing_notebooks/
|   |-- Data_test_notebook.ipynb
|   |-- risk_waterfalls.ipynb
|   |-- style_factors_analysis.ipynb
|   |-- country_sector_factors_analysis_MSCI.ipynb
|   `-- country_sector_factors_analysis_ETF_proxies.ipynb
|-- historical_data/
`-- .venv/
```

## Data sources

See [`data_summary.md`](data_summary.md) for how each data type is fetched,
cached and shaped, including cache keys, caveats and cleaning steps.

At a high level:

- **Syfe** portfolio pages (live and Wayback snapshots) supply holdings,
  allocations, the fund's monthly return history and an embedded benchmark
  series (labelled `MSCI All Country World Index`, keyed `MSCI World`).
- **Yahoo Finance** supplies ETF/index prices for benchmarks and country/sector
  proxies.
- **Kenneth R. French Data Library** supplies the Fama/French 5 Factors for
  style analysis.
- **MSCI** public index endpoints supply country and GICS sector total-return
  levels for the index-based attribution path.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

## Running the notebooks

final_submission.ipynb presents a comprehensive overview of this project's major features.

Notebooks import `syfe_portfolio_utils` from the project root. 

To execute one of the preliminary experiments in `testing_notebooks/`, put the project root on
`PYTHONPATH` first:

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute testing_notebooks\style_factors_analysis.ipynb
```

Data caches are written under `historical_data/` (anchored to the package root,
so it resolves from any working directory).

## Notes and limitations

- Syfe publishes monthly data only; finer candle sizes are rejected and coarser
  ones are compounded from monthly returns.
- The Fama/French style analysis uses the Developed Markets dataset, which does
  not include mainland China; the impact of China equity holdings appears in alpha/residual.
- ETF-proxy attribution includes ETF fees and tracking noise; the MSCI path uses
  index total returns instead.
- Benchmark series are not interchangeable. Syfe's payload stores a series
  under `MSCI World` but labels it `MSCI All Country World Index`; the Yahoo
  `ACWI` ETF and the MSCI ACWI index (`892400`) are separate series. Beta and
  tracking error depend on which one is used (36 months: embedded ~0.93 /
  ~2.84%, ACWI ETF ~0.77 / ~5.58%, MSCI ACWI index ~0.73 / ~5.91%).
- This repository is for research and education, and should not be taken as investment advice.

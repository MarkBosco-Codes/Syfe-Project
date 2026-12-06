# Data Fetching Summary

This document summarises how each data type is fetched, cached, and shaped in
`syfe_portfolio_utils`, together with caveats and cleaning steps performed before
the data is consumed by the notebooks/analysis.

All caches live under `historical_data/` (configurable via `cache_dir`) and are
JSON files produced/consumed by `CacheManager` in `syfe_portfolio_utils/utils.py`.

## Cache layout

`CacheManager` supports two key forms:

- Structured key with `/` separators -> per-id subdirectory layout, e.g.
  `yfinance/AAPL/1d` -> `historical_data/yfinance/AAPL/1d.json`.
- Legacy flat key -> old behaviour where slashes/colons are replaced by `_`, e.g.
  `yfinance_MSFT_1d` -> `historical_data/yfinance_MSFT_1d.json` (used as fallback).

Current cache key usage:

| Data type | Cache key | File |
|---|---|---|
| Syfe fund (returns / composition) | `syfe/<fund>/portfolio` | `historical_data/syfe/<fund>/portfolio.json` |
| Yahoo Finance ticker | `yfinance/<ticker>/<interval>` | `historical_data/yfinance/<ticker>/<interval>.json` |
| Fama/French developed 5 factors | `fama_french/developed_5_factors` | `historical_data/fama_french/developed_5_factors.json` |
| MSCI index | `msci/<index_code>/<VARIANT>_<CCY>_<freq>` | `historical_data/msci/<index_code>/...` |
| Wayback index | `wayback/<fund>/index` | `historical_data/wayback/<fund>/index.json` |
| Wayback snapshot | `wayback/<fund>/snapshots/<timestamp>` | `historical_data/wayback/<fund>/snapshots/<timestamp>.json` |

## Data types

### 1. Syfe fund returns and composition

- **Module:** `syfe_portfolio_utils/fetch_data.py` (`SyfeDataFetcher`,
  public wrappers `getSyfeFundReturns`, `getSyfeFundComposition`).
- **Process:** `SyfeDataFetcher` targets `https://www.syfe.com/core/<fund_name>`,
  fetches the HTML page, extracts the JSON payload assigned to
  `portfolioDataStringified` via `extract_json_after_token`, and caches the parsed
  payload (fund name, fetched_at, source_url, data) under the fund's subdirectory.
- **Returns shape:** monthly cumulative index levels (base 100) from
  `monthlyPastReturnData[<risk_level>]`; simple monthly returns are formed as
  `levels / levels.shift(1) - 1`.
- **Composition shape:** `SyfeComposition` dataclass with fund_name, risk_level,
  asset_allocation, etf_allocation, etf_composition, composition_summary, sectors,
  countries, top_ten_holdings, update_date.

- **Caveats:**
  - Syfe publishes monthly data only; candle sizes finer than monthly raise.
  - Start-date filtering is "strictly after" for returns (a return dated on the
    start day describes the period ending that day).
  - The embedded benchmark is keyed `MSCI World` but labelled `MSCI All Country
    World Index` in `benchmarkDetails`; these are different indices. The Yahoo
    `ACWI` ETF and MSCI ACWI index (`892400`) are separate series, so beta and
    tracking error must state which benchmark was used.
- **Cleaning steps:**
  - `_risk_level` picks the correct risk-tier key from the payload (first from
    `monthlyPastReturnData[].syfe` keys, or allocation fallback).
  - Levels -> returns conversion (base-100 cumulative -> simple returns).
- **Sample (cache payload / shape):**
  ```json
  {
    "fund_name": "equity100",
    "fetched_at": "2026-12-06T11:00:00+00:00",
    "source_url": "https://www.syfe.com/core/equity100",
    "data": {
      "monthlyPastReturnData": [
        {
          "date": "2025-12-31",
          "syfe": {
            "moderate": 0.0123
          }
        }
      ],
      "countries": [
        { "name": "United States", "percentage": 70.1 }
      ]
    }
  }
  ```
  The **fund_name**, **monthlyPastReturnData**, **risk_level** (e.g. **moderate**), and
  **date** fields are used for returns; composition uses **countries**, **sectors**,
  **holdings**, and **etf_allocation** (sample value **equity100** identifies the fund).

### 2. Yahoo Finance ticker returns / prices

- **Module:** `syfe_portfolio_utils/fetch_data.py` (`YFinanceDataFetcher`,
  wrapper `getYFinanceReturns`).
- **Process:** per-ticker cache key `yfinance/<ticker>/<interval>`; downloads via
  `yf.Ticker(ticker).history(start, end, interval, auto_adjust=True)`; caches close
  prices plus `data_start`/`data_end` metadata; cache hit only if coverage
  (`_covers`, tolerance of 5 days) covers the requested window.
- **Returns shape:** prices at base interval -> resample to requested candle ->
  `resampled / resampled.shift(1) - 1` -> dropna -> filter by start/end -> simple
  decimal returns named after ticker.

- **Caveats:**
  - Interval-specific caching (1d/1h); lookback buffers per candle size.
  - Missing/failed downloads raise `ValueError` when no price data is returned.
- **Cleaning steps:** sort/tz-normalise close series; derive simple returns via
  period-end resampling (not log).
- **Sample (cache payload / shape):**
  ```json
  {
    "ticker": "AAPL",
    "interval": "1d",
    "fetched_at": "2026-12-06T11:00:00+00:00",
    "requested_start": "2023-09-30",
    "requested_end": "2026-09-30",
    "data_start": "2023-10-01",
    "data_end": "2026-09-30",
    "close": {
      "2025-12-30": 233.11,
      "2025-12-31": 234.56
    }
  }
  ```
  The **ticker**, **interval**, **data_start**/**data_end**, and **close** fields are
  used to build returns; sample value **AAPL** identifies the ticker.

### 3. Fama/French developed factors

- **Module:** `syfe_portfolio_utils/factors.py` (`FamaFrenchDataFetcher`,
  wrapper `getFamaFrenchDeveloped5Factors`).
- **Process:** downloads the Developed 5 Factors CSV zip, parses the first monthly
  block, replaces the `-99.99` sentinel with NaN, converts to decimals.
- **Shape:** monthly DataFrame indexed by date with columns `Mkt-RF`, `SMB`, `HML`,
  `RMW`, `CMA`, and `RF` (risk-free).

- **Caveats:** Developed-markets dataset only; emerging markets not covered.
- **Cleaning steps:** sentinel handling; monthly alignment.
- **Sample (monthly factor rows):**
  | Date | **Mkt-RF** | **SMB** | **HML** | **RMW** | **CMA** | **RF** |
  |---|---:|---:|---:|---:|---:|---:|
  | 2025-11-30 | 0.0084 | -0.0021 | 0.0035 | 0.0012 | -0.0008 | 0.0039 |
  | 2025-12-31 | 0.0102 | 0.0045 | -0.0032 | 0.0021 | -0.0014 | 0.0048 |

  The **Mkt-RF**, **SMB**, **HML**, **RMW**, **CMA**, and **RF** columns are used in the
  factor regression; sample values include **0.0102**, **0.0045**, and **0.0048**.

### 4. MSCI country / sector factors

- **Module:** `syfe_portfolio_utils/msci.py` (`MSCIDataFetcher`,
  wrappers `getMSCIIndexReturns`, `getMSCICountryReturns`, `getMSCISectorReturns`,
  `getSyfeMSCIAllocationAttribution`).
- **Process:** fetches index levels from MSCI’s public index performance endpoint
  (`getLevelDataForGraph`, with fallback to the
  `/indexes/api/index/performance` shape you provided); retries with exponential
  backoff until success or a 5-minute budget elapses; converts levels to simple
  monthly returns (`pct_change` on month-end levels).
- **Shape:** wide DataFrame, index = monthly dates, columns = bucket names
  (countries from `SYFE_COUNTRY_TO_MSCI`; sectors from `SYFE_SECTOR_TO_MSCI` +
  `Cash and/or Derivatives` = 0 + `Other` = ACWI).
- **Caveats:** NETR return variant, USD currency, monthly frequency; occasional
  MSCI rate-limit/challenge responses -> retry/fallback path.
- **Cleaning steps:** bucket skip/warn when MSCI returns cannot be loaded; bucket
  naming/ordering via `SECTOR_ORDER`.
- **Sample (cached levels payload / shape):**
  ```json
  {
    "index_code": "984000",
    "variant": "NETR",
    "currency": "USD",
    "frequency": "monthly",
    "fetched_at": "2026-12-06T11:00:00+00:00",
    "levels": [
      { "date": "2025-11-30", "level": 14820.10 },
      { "date": "2025-12-31", "level": 15000.25 }
    ]
  }
  ```
  The **index_code**, **variant**, **currency**, **frequency**, and **levels** fields
  are used; index **984000** maps to the **United States** bucket and yields a sample
  monthly return of **0.0122**.

### 6. Historical allocation (Wayback)

- **Module:** `syfe_portfolio_utils/historical_allocation.py`
  (`WaybackClient`, `SyfeHistoricalAllocationFetcher`, wrapper
  `getSyfeAllocationHistory`).
- **Process:** CDX query for archived captures of `https://www.syfe.com/core/<fund>`
  (`list_snapshots`, with cache); `get_snapshots` keeps latest capture per calendar
  day inside the requested window; `load_snapshot` fetches/parses snapshot via
  `https://web.archive.org/web/<timestamp>id_/<url>` and extracts
  `portfolioDataStringified` JSON; cache snapshot payloads under
  `wayback/<fund>/snapshots/<timestamp>.json`.
- **Shape:** tidy long DataFrames per dataset (`country`, `sector`, `holdings`,
  `etf`); `get_wide` pivots to date x category percentage tables, merges case
  variants, and optionally folds tail buckets into `Other`.
- **Caveats:** snapshot coverage is sparse/incomplete (not a trading calendar); e.g.
  first capture for equity100 is 2023-11-13 and latest 2026-08-10; unusable
  snapshots are skipped with a warning.
- **Cleaning steps:** holdings filtered (drop zero-weight/`HIDE*`), risk level
  inferred per snapshot, case-variant column merge.
- **Sample (cached snapshot payload / shape):**
  ```json
  {
    "timestamp": "20251112234334",
    "snapshot_url": "https://web.archive.org/web/20251112234334id_/https://www.syfe.com/core/equity100",
    "risk_level": "moderate",
    "countries": [
      { "name": "United States", "code": "usa", "percentage": 70.1 }
    ],
    "sectors": [
      { "name": "Information Technology", "code": "45", "percentage": 32.5 }
    ],
    "holdings": [
      { "name": "NVIDIA Corp", "ticker": "NVDA", "weight": 5.2 }
    ],
    "etf_allocation": { "SPY": 60.0 },
    "asset_allocation": [],
    "update_date": { "as_of": "2025-11-12" }
  }
  ```
  The **timestamp**, **risk_level**, **countries**, **sectors**, **holdings**, and
  **etf_allocation** fields are used; sample values include **2025-11-12**,
  **United States**, and **SPY**.

## Attribution input conventions

- Attribution uses simple monthly returns (decimals) aligned to a monthly period
  grid; contributions are computed as `mean(weight_i,t * return_i,t)` annualised
  linearly (× periods per year); compounded return computed geometrically as
  `(1 + returns).prod() - 1`.
- Country and Sector bucket returns can be sourced from MSCI indices
  (`getSyfeMSCIAllocationAttribution`) or ETF proxies
  (`getSyfeAllocationAttribution`).
- **Sample (monthly attribution inputs):**
  | Date | **weight_i,t** | **return_i,t** | **portfolio_return_t** |
  |---|---:|---:|---:|
  | 2025-11-30 | 0.695 | 0.0095 | 0.0108 |
  | 2025-12-31 | 0.701 | 0.0123 | 0.0156 |

  The **weight_i,t**, **return_i,t**, and **portfolio_return_t** fields are used in
  attribution; sample values include **0.701**, **0.0123**, and **0.0156**.

## Notes

- The first notebook execution after purging `historical_data/` refetched Syfe,
  Wayback, Fama/French, yfinance (ACWI/proxies), and MSCI data successfully (no cell
  errors observed).
- MSCI live endpoint intermittently returns challenge/rate-limit responses; the
  fetcher now retries with exponential backoff within a 5-minute budget and falls
  back to the performance endpoint before skipping a bucket.

"""Central registry of markets, countries, sectors and their return proxies.

Single source of truth for bucket -> proxy mappings so the attribution, MSCI
and risk modules share one set of identifiers instead of maintaining parallel
dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Market:
    """A country bucket and its return proxies."""

    name: str
    etf: Optional[str] = None          # US-listed ETF ticker (ETF-proxy path)
    msci: Optional[str] = None         # MSCI ACWI index code (NETR, USD)


@dataclass(frozen=True)
class SectorMarket:
    """A GICS sector bucket and its return proxies."""

    name: str
    etf: Optional[str] = None
    msci: Optional[str] = None


COUNTRY_MARKETS: Dict[str, Market] = {
    "United States": Market("United States", etf="SPY", msci="984000"),
    "China": Market("China", etf="MCHI", msci="302400"),
    "Japan": Market("Japan", etf="EWJ", msci="939200"),
    "Switzerland": Market("Switzerland", etf="EWL", msci="998100"),
    "France": Market("France", etf="EWQ", msci="925000"),
    "Germany": Market("Germany", etf="EWG", msci="903200"),
    "Australia": Market("Australia", etf="EWA", msci="903600"),
    "United Kingdom": Market("United Kingdom", etf="EWU", msci="982600"),
    "Netherlands": Market("Netherlands", etf="EWN"),
    "Spain": Market("Spain", etf="EWP"),
    "Italy": Market("Italy", etf="EWI"),
    "Canada": Market("Canada", etf="EWC"),
    "Taiwan": Market("Taiwan", etf="EWT"),
    "Other": Market("Other", etf="EFA", msci="991000"),
}

SECTOR_MARKETS: Dict[str, SectorMarket] = {
    "Information Technology": SectorMarket("Information Technology", etf="XLK", msci="106752"),
    "Financials": SectorMarket("Financials", etf="XLF", msci="106751"),
    "Industrials": SectorMarket("Industrials", etf="XLI", msci="106747"),
    "Consumer Discretionary": SectorMarket("Consumer Discretionary", etf="XLY", msci="106748"),
    "Health Care": SectorMarket("Health Care", etf="XLV", msci="106750"),
    "Communication Services": SectorMarket("Communication Services", etf="XLC", msci="106753"),
    "Consumer Staples": SectorMarket("Consumer Staples", etf="XLP", msci="106749"),
    "Real Estate": SectorMarket("Real Estate", etf="XLRE", msci="106755"),
    "Materials": SectorMarket("Materials", etf="XLB", msci="106746"),
    "Utilities": SectorMarket("Utilities", etf="XLU", msci="106754"),
    "Energy": SectorMarket("Energy", etf="XLE", msci="106745"),
    "Cash and/or Derivatives": SectorMarket("Cash and/or Derivatives", etf=None, msci=None),
    "Other": SectorMarket("Other", etf="SPY"),
}

REGION_PROXIES: Dict[str, str] = {
    "United States": "SPY",
    "Developed ex-US": "EFA",
    "Emerging Markets": "IEMG",
}


def country_proxies() -> Dict[str, Optional[str]]:
    """Country bucket -> ETF ticker (None / 0 means a zero-return cash bucket)."""
    return {name: m.etf for name, m in COUNTRY_MARKETS.items()}


def sector_proxies() -> Dict[str, Optional[str]]:
    """Sector bucket -> ETF ticker (None means a zero-return cash bucket)."""
    return {name: m.etf for name, m in SECTOR_MARKETS.items()}


SYFE_COUNTRY_TO_MSCI: Dict[str, str] = {
    name: m.msci for name, m in COUNTRY_MARKETS.items() if m.msci
}
SYFE_SECTOR_TO_MSCI: Dict[str, str] = {
    name: m.msci for name, m in SECTOR_MARKETS.items() if m.msci
}

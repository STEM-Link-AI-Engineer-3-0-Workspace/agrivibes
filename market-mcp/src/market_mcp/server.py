"""Serve exact-week and guaranteed prices from the synthetic dataset."""

import csv
from datetime import date
from pathlib import Path

from fastmcp import FastMCP

PriceResult = dict[str, str | int | bool]


def create_server() -> FastMCP:
    package_dir = Path(__file__).resolve().parent
    prices_path = package_dir / "data" / "prices.csv"
    if not prices_path.is_file():
        # An editable install reads the same CSV directly from the project tree.
        prices_path = package_dir.parents[1] / "data" / "prices.csv"

    market_prices: dict[tuple[str, str], PriceResult] = {}
    guaranteed_prices: dict[str, PriceResult] = {}
    with prices_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            variety_key = row["variety"].strip().casefold()
            price_info = {
                "variety": row["variety"],
                "currency": row["currency"],
                "unit": row["unit"],
                "is_synthetic": row["is_synthetic"] == "true",
            }
            week_start = row["week_start"]
            market_prices[variety_key, week_start] = {
                **price_info,
                "week_start": week_start,
                "market_price": int(row["market_price"]),
            }
            guaranteed_prices[variety_key] = {
                **price_info,
                "guaranteed_price": int(row["guaranteed_price"]),
            }

    mcp = FastMCP("AgriVibe Market MCP", mask_error_details=True)

    @mcp.tool
    def get_market_price(variety: str, week_start: str) -> PriceResult:
        """Look up a weekly market price in synthetic demo data using a Monday (YYYY-MM-DD)."""
        try:
            week = date.fromisoformat(week_start)
        except ValueError:
            return {"status": "unavailable", "reason": "week_start must be a Monday in YYYY-MM-DD format."}
        if week.isoformat() != week_start or week.weekday() != 0:
            return {"status": "unavailable", "reason": "week_start must be a Monday in YYYY-MM-DD format."}

        variety_key = variety.strip().casefold()
        if variety_key not in guaranteed_prices:
            return {"status": "unavailable", "reason": "Variety is not in the demo dataset."}
        result = market_prices.get((variety_key, week_start))
        if result is None:
            return {"status": "unavailable", "reason": "No market price for that variety and week."}
        return result

    @mcp.tool
    def get_guaranteed_price(variety: str) -> PriceResult:
        """Look up a guaranteed price by variety in synthetic demo data."""
        result = guaranteed_prices.get(variety.strip().casefold())
        if result is None:
            return {"status": "unavailable", "reason": "Variety is not in the demo dataset."}
        return result

    return mcp

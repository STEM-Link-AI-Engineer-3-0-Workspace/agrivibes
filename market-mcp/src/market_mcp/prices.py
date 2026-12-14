"""The price book: loads the made-up price file and answers lookups. No MCP here, just data."""

import json
from dataclasses import dataclass
from pathlib import Path

PRICE_FILE = Path(__file__).parent / "prices.json"  # next to this file, inside the package


class PriceNotFound(LookupError):
    """A lookup the data cannot answer: unknown variety or week. The message says what exists."""


@dataclass(frozen=True)
class WeeklyPrice:
    """One row of the file: the farm-gate price of one variety in one week."""

    variety: str
    week: str  # ISO week, e.g. "2026-W49"
    week_start: str  # that week's Monday, e.g. "2026-11-30"
    price: float


class PriceBook:
    """Every price in the file, with the two lookups the MCP tools need."""

    def __init__(self, note: str, unit: str, guaranteed: dict[str, float], weekly: list[WeeklyPrice]):
        self.note = note  # "MADE-UP DATA ..." goes out with every answer
        self.unit = unit  # "LKR per kg"
        self.guaranteed = guaranteed  # {"Nadu": 120, "Samba": 125}
        self.weekly = weekly  # 12 WeeklyPrice rows

    @classmethod
    def load(cls, path: Path = PRICE_FILE) -> "PriceBook":
        """Reads the JSON file into a PriceBook. Tests can pass another file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        weekly = [WeeklyPrice(**row) for row in raw["weekly_prices"]]  # dict -> dataclass, fails on bad keys
        return cls(raw["note"], raw["unit"], raw["guaranteed_prices"], weekly)

    def varieties(self) -> list[str]:
        """The varieties in the file. Example: ["Nadu", "Samba"]."""
        return sorted({row.variety for row in self.weekly})

    def _variety(self, name: str) -> str:
        """Matches any spelling to the file's: "nadu " -> "Nadu". Unknown -> PriceNotFound."""
        for variety in self.varieties():
            if variety.lower() == name.strip().lower():
                return variety
        raise PriceNotFound(f"No prices for variety '{name}'. Known varieties: {', '.join(self.varieties())}.")

    def price(self, variety: str, week: str = "latest") -> WeeklyPrice:
        """One variety's price in one week.

        week: "latest" = newest week in the file, "previous" = the week before it, or an ISO week.
        Example: price("nadu", "previous") -> WeeklyPrice("Nadu", "2026-W49", "2026-11-30", 118)
        """
        name = self._variety(variety)
        rows = sorted((r for r in self.weekly if r.variety == name), key=lambda r: r.week)  # oldest -> newest
        if week == "latest":
            return rows[-1]
        if week == "previous":
            return rows[-2]
        for row in rows:
            if row.week == week:
                return row
        raise PriceNotFound(f"No price for {week}. Weeks in the data: {', '.join(r.week for r in rows)}.")

    def guaranteed_price(self, variety: str) -> float:
        """The government's guaranteed purchase price (made up). Example: "samba" -> 125."""
        return self.guaranteed[self._variety(variety)]
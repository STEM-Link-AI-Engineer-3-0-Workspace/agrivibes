"""The market-mcp server: two read-only tools over the PriceBook."""

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from market_mcp.prices import PriceBook, PriceNotFound

# Sent once when a client connects. The backend adds it to the Market agent's prompt.
INSTRUCTIONS = (
    "Read-only paddy market prices for Sri Lanka, from a small MADE-UP data set. "
    "Prices are farm-gate, in LKR per kg, one per variety per week. "
    "For 'this week' or 'now' use week='latest'; for 'last week' use week='previous'. "
    "Always tell the farmer the week and the unit, and that the data is made up."
)
# Hints for the client and the model: these tools only read. They enforce nothing.
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

# Reused by both tools, so the model sees the same description for the same argument.
Variety = Annotated[str, Field(description="Paddy variety, e.g. 'Nadu' or 'Samba'.")]


def create_server(book: PriceBook) -> FastMCP:
    """Builds the MCP server around a PriceBook. Tests pass their own book."""
    
    
    mcp=FastMCP(
        name="AgriVibe Market MCP",
        instructions=INSTRUCTIONS,
        mask_error_details=True)
    
    
    @mcp.tool(name="get_market_price", annotations=READ_ONLY)
    def get_market_price(
        variety: Variety,
        week: Annotated[
            str, Field(description="'latest', 'previous', or an ISO week such as '2026-W47'.")
        ] = "latest",
    ) -> dict:
        """The farm-gate price of one paddy variety in one week."""
        try:
            row = book.price(variety, week)  # e.g. ("nadu", "previous") -> W49, 118
        except PriceNotFound as error:
            raise ToolError(str(error)) from error  # the message lists what does exist
        return {
            "variety": row.variety,
            "week": row.week,
            "week_start": row.week_start,
            "price": row.price,
            "unit": book.unit,
            "note": book.note,  # the made-up label travels with every number
        }
        
        

    @mcp.tool(name="get_guaranteed_price", annotations=READ_ONLY)
    def get_guaranteed_price(variety: Variety) -> dict:
        """The government's guaranteed purchase price for one paddy variety."""
        try:
            price = book.guaranteed_price(variety)  # e.g. "samba" -> 125
        except PriceNotFound as error:
            raise ToolError(str(error)) from error
        return {
            "variety": variety.strip().title(),
            "guaranteed_price": price,
            "unit": book.unit,
            "note": book.note,
        }

    return mcp
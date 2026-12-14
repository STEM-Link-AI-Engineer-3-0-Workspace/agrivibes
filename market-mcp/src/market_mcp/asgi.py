"""ASGI app for uvicorn: uvicorn market_mcp.asgi:app --port 8002"""

from market_mcp.prices import PriceBook
from market_mcp.server import create_server

# The only place the real file is loaded. Stateless HTTP: each request stands alone (FieldSat does the same).
app = create_server(PriceBook.load()).http_app(stateless_http=True, json_response=True)
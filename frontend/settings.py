"""Settings, read once from .env in this folder. Variables already set in the environment win."""

import ipaddress
import os
import re
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_COOKIE_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$", re.ASCII)
_HOSTNAME_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$",
    re.ASCII,
)


def parse_bool_env(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def validate_cookie_name(raw_name: str | None) -> str:
    cleaned = (raw_name or "").strip()
    if not cleaned or not _COOKIE_NAME_PATTERN.fullmatch(cleaned):
        raise ValueError("AUTH_COOKIE_NAME must be a valid RFC cookie-name token.")
    return cleaned


def validate_public_api_url(raw_url: str | None) -> str:
    """Validate browser-facing AGRIVIBE_PUBLIC_API when AUTH_ENABLED=true.

    Rejects missing URLs, embedded credentials, non-root paths, query/fragment components,
    and single-label internal Docker hostnames (e.g. `http://backend:8000`).
    """
    if raw_url is None or not raw_url.strip():
        raise ValueError("AGRIVIBE_PUBLIC_API must be set to a browser-accessible URL when AUTH_ENABLED=true.")

    cleaned = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("AGRIVIBE_PUBLIC_API must be a valid URL.")

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        raise ValueError("AGRIVIBE_PUBLIC_API must be a valid URL.") from None

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("AGRIVIBE_PUBLIC_API must not contain embedded credentials.")
    if parsed.netloc.endswith(":") or (port is not None and not (1 <= port <= 65535)):
        raise ValueError("AGRIVIBE_PUBLIC_API must specify a valid port.")

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("AGRIVIBE_PUBLIC_API must use http:// or https://.")

    hostname = (parsed.hostname or "").lower()
    if not hostname or len(hostname) > 253:
        raise ValueError("AGRIVIBE_PUBLIC_API must include a valid hostname.")

    is_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_ip = True
    except ValueError:
        if not _HOSTNAME_PATTERN.fullmatch(hostname):
            raise ValueError("AGRIVIBE_PUBLIC_API must include a valid hostname.") from None

    is_local = hostname in _LOCAL_HOSTS
    # Reject internal Docker Compose hostnames such as `backend` (single-label non-localhost).
    if not is_local and not is_ip and "." not in hostname:
        raise ValueError(
            "AGRIVIBE_PUBLIC_API must be a browser-accessible hostname, not an internal Docker service name."
        )
    if not is_local and scheme != "https":
        raise ValueError("Non-local AGRIVIBE_PUBLIC_API must use https://.")

    if parsed.fragment or "#" in cleaned:
        raise ValueError("AGRIVIBE_PUBLIC_API must not contain a URL fragment.")
    if parsed.query:
        raise ValueError("AGRIVIBE_PUBLIC_API must not contain query parameters.")
    if parsed.path not in ("", "/"):
        raise ValueError("AGRIVIBE_PUBLIC_API must not include a URL path.")

    return cleaned.rstrip("/")


API = os.getenv("AGRIVIBE_API", "http://127.0.0.1:8000")
# Session 2 uses the earlier, in-memory backend. The default remains the full-stack API.
BACKEND_MODE = os.getenv("AGRIVIBE_BACKEND_MODE", "fullstack")
if BACKEND_MODE not in {"fullstack", "lesson2"}:
    raise ValueError("AGRIVIBE_BACKEND_MODE must be fullstack or lesson2")
LESSON2_USER_ID = os.getenv("AGRIVIBE_LESSON2_USER_ID", "farmer-001")
# Seconds to wait for one chat turn. A decision question whose knowledge agent runs many searches
# has taken two minutes, and a timeout looks like a broken app.
TIMEOUT = float(os.getenv("AGRIVIBE_TIMEOUT", "180"))

AUTH_ENABLED = parse_bool_env(os.getenv("AUTH_ENABLED"), default=False)
AUTH_COOKIE_NAME = validate_cookie_name(os.getenv("AUTH_COOKIE_NAME", "agrivibe_session"))
PUBLIC_API = (
    validate_public_api_url(os.getenv("AGRIVIBE_PUBLIC_API"))
    if AUTH_ENABLED
    else (os.getenv("AGRIVIBE_PUBLIC_API", "").strip().rstrip("/") or None)
)

# Who the backend acts for. The backend decides this from its own .env; this copy, kept in sync by
# hand, is only for the page and the log. It is never sent: the backend would not accept it anyway.
FARMER_ID = LESSON2_USER_ID if BACKEND_MODE == "lesson2" else os.getenv("FARMER_ID", "frm_7f3a9c2e")
FARMER_NAME = os.getenv("FARMER_NAME", "Nimal Perera")

# Shown on the empty chat; a click sends the question. The last three fail or stall on purpose.
SUGGESTIONS = [
    "Is my Minneriya paddy field stressed?",
    "Should I spray fungicide on my Minneriya field this week?",
    "What is the urea rate for Bg 352?",
    "Is field SL-PADDY-SAT-FAIL stressed?",
    "Has it rained much on field SL-PADDY-WEATHER-FAIL?",
    "Should I apply urea on field SL-PADDY-SLOW this week?",
]

"""Shared PostgreSQL integration-test URL/schema safety guards and isolated schema lifecycle."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

ALLOWED_TEST_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_TEST_DB_SCHEMES = frozenset({"postgres", "postgresql"})
REQUIRED_TEST_DB_NAME = "agrivibe_test"
DISALLOWED_TEST_DB_QUERY_PARAMS = frozenset({"host", "hostaddr", "port", "dbname", "service", "servicefile"})
TEST_SCHEMA_PATTERN = re.compile(r"^test_agrivibe_[0-9a-f]{12}$", re.ASCII)


def validate_test_database_url(raw_url: str | None) -> str:
    """Validate that TEST_DATABASE_URL points only to the dedicated local test database.

    Never includes credentials or the full URL in raised error messages.
    """
    if raw_url is None or not raw_url.strip():
        raise ValueError("TEST_DATABASE_URL must be a non-empty PostgreSQL URL.")

    cleaned = raw_url.strip()
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port  # Validates numeric port range when present.
    except ValueError as error:
        raise ValueError("TEST_DATABASE_URL is malformed.") from error

    if parsed.scheme.lower() not in ALLOWED_TEST_DB_SCHEMES:
        raise ValueError("TEST_DATABASE_URL must use the postgres:// or postgresql:// scheme.")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("TEST_DATABASE_URL must include a hostname.")
    if hostname not in ALLOWED_TEST_DB_HOSTS:
        raise ValueError(
            "TEST_DATABASE_URL host is not allowed; only localhost, 127.0.0.1, and ::1 are permitted."
        )

    if not parsed.path.startswith("/"):
        raise ValueError("TEST_DATABASE_URL must specify a valid database name.")

    db_name = parsed.path.removeprefix("/")
    if not db_name or "/" in db_name:
        raise ValueError("TEST_DATABASE_URL must specify a valid database name.")
    if db_name != REQUIRED_TEST_DB_NAME:
        raise ValueError(f"TEST_DATABASE_URL must target the dedicated '{REQUIRED_TEST_DB_NAME}' database.")

    if parsed.fragment or "#" in cleaned:
        raise ValueError("TEST_DATABASE_URL must not include a URL fragment.")

    for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
        normalized_key = key.strip().lower()
        if not normalized_key:
            raise ValueError("TEST_DATABASE_URL contains an empty query parameter name.")
        if normalized_key in DISALLOWED_TEST_DB_QUERY_PARAMS:
            raise ValueError("TEST_DATABASE_URL must not override connection target via query parameters.")

    return cleaned


def validate_test_schema_name(schema: str) -> str:
    """Allow only fixture-generated test schema names matching test_agrivibe_<12 hex>."""
    if not isinstance(schema, str) or not TEST_SCHEMA_PATTERN.fullmatch(schema):
        raise ValueError("Refusing non-fixture schema name; expected 'test_agrivibe_<12 lowercase hex>'.")
    return schema


def _strip_search_path_options(raw_options: str) -> list[str]:
    """Remove any existing search_path directives while preserving unrelated Postgres options."""
    tokens = shlex.split(raw_options)
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "-c" and i + 1 < len(tokens) and tokens[i + 1].startswith("search_path="):
            i += 2
            continue
        if token.startswith("-csearch_path=") or token.startswith("--search_path="):
            i += 1
            continue
        kept.append(token)
        i += 1
    return kept


def with_search_path(url: str, schema: str) -> str:
    """Return a URL scoped to `schema` via `options=-csearch_path=<schema>`, preserving other params."""
    valid_schema = validate_test_schema_name(schema)
    parsed = urlsplit(url)
    existing_params = parse_qsl(parsed.query, keep_blank_values=True)

    other_params: list[tuple[str, str]] = []
    preserved_tokens: list[str] = []
    for key, value in existing_params:
        if key == "options":
            preserved_tokens.extend(_strip_search_path_options(value))
        else:
            other_params.append((key, value))

    preserved_tokens.append(f"-csearch_path={valid_schema}")
    merged_options = " ".join(preserved_tokens)
    final_params = [*other_params, ("options", merged_options)]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(final_params), parsed.fragment))


def extract_test_schema(scoped_url: str) -> str:
    """Extract and validate the fixture schema name from a scoped PostgreSQL URL."""
    params = dict(parse_qsl(urlsplit(scoped_url).query, keep_blank_values=True))
    options = params.get("options", "")
    for token in shlex.split(options):
        if token.startswith("-csearch_path="):
            return validate_test_schema_name(token.removeprefix("-csearch_path="))
    raise AssertionError("Scoped URL did not contain a valid -csearch_path option.")


@contextmanager
def isolated_postgres_schema(raw_url: str | None = None) -> Iterator[str]:
    """Provision and tear down a single isolated PostgreSQL schema for an integration test."""
    url_value = os.getenv("TEST_DATABASE_URL") if raw_url is None else raw_url
    if not url_value:
        pytest.skip("TEST_DATABASE_URL is not set; skipping PostgreSQL integration test.")

    admin_url = validate_test_database_url(url_value)
    schema = validate_test_schema_name(f"test_agrivibe_{uuid4().hex[:12]}")
    schema_created = False

    try:
        with psycopg.connect(admin_url, autocommit=True) as admin_conn:
            admin_conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        schema_created = True
        scoped_url = with_search_path(admin_url, schema)
        yield scoped_url
    finally:
        if schema_created:
            safe_schema = validate_test_schema_name(schema)
            with psycopg.connect(admin_url, autocommit=True) as cleanup_conn:
                cleanup_conn.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(safe_schema))
                )

"""PostgreSQL persistence test infrastructure and URL/schema safety guards (Phase 2.4a)."""

import os
import re
import shlex
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

ALLOWED_TEST_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_TEST_DB_SCHEMES = frozenset({"postgres", "postgresql"})
REQUIRED_TEST_DB_NAME = "agrivibe_test"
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

    db_name = parsed.path.lstrip("/")
    if not db_name or "/" in db_name:
        raise ValueError("TEST_DATABASE_URL must specify a valid database name.")
    if db_name != REQUIRED_TEST_DB_NAME:
        raise ValueError(f"TEST_DATABASE_URL must target the dedicated '{REQUIRED_TEST_DB_NAME}' database.")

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


@pytest.fixture
def postgres_schema_url():
    """Provision and tear down an isolated PostgreSQL schema for a single integration test."""
    raw_url = os.getenv("TEST_DATABASE_URL")
    if not raw_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping PostgreSQL integration test.")

    admin_url = validate_test_database_url(raw_url)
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


# --- Offline unit tests (no PostgreSQL server required) ---


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        "not-a-url",
        "http://127.0.0.1:5432/agrivibe_test",
        "sqlite:///agrivibe_test.db",
        "postgresql://user:secret-pw-123@127.0.0.1:notaport/agrivibe_test",
        "postgresql://user:secret-pw-123@127.0.0.1:5432",
        "postgresql://user:secret-pw-123@127.0.0.1:5432/",
        "postgresql://user:secret-pw-123@127.0.0.1:5432/agrivibe_test/extra",
        "postgresql:///agrivibe_test",
    ],
)
def test_rejects_missing_or_malformed_test_database_urls(bad_url):
    with pytest.raises(ValueError) as exc_info:
        validate_test_database_url(bad_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "good_url",
    [
        "postgresql://user:pw@localhost:5432/agrivibe_test",
        "postgres://user:pw@127.0.0.1:5433/agrivibe_test",
        "postgresql://user:pw@[::1]:5432/agrivibe_test?sslmode=disable",
    ],
)
def test_accepts_only_loopback_hosts(good_url):
    assert validate_test_database_url(good_url) == good_url


@pytest.mark.parametrize(
    "disallowed_url",
    [
        "postgresql://agrivibe:secret-pw-123@postgres:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@10.0.0.5:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@192.168.1.20:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@db.example.com:5432/agrivibe_test",
    ],
)
def test_rejects_compose_postgres_and_remote_hosts(disallowed_url):
    with pytest.raises(ValueError, match="not allowed") as exc_info:
        validate_test_database_url(disallowed_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "wrong_db_url",
    [
        "postgresql://agrivibe:secret-pw-123@localhost:5432/agrivibe",
        "postgresql://agrivibe:secret-pw-123@127.0.0.1:5432/postgres",
        "postgresql://agrivibe:secret-pw-123@[::1]:5432/agrivibe_prod",
    ],
)
def test_rejects_non_test_database_names(wrong_db_url):
    with pytest.raises(ValueError, match="agrivibe_test") as exc_info:
        validate_test_database_url(wrong_db_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "query",
    [
        "sslmode=disable&options=-csearch_path%3Dpublic+-cstatement_timeout%3D5000&connect_timeout=5",
        "sslmode=disable&options=-c+search_path%3Dpublic+-c+statement_timeout%3D5000&connect_timeout=5",
        (
            "sslmode=disable"
            "&options=-csearch_path%3Dpublic+-c+search_path%3Dother"
            "&options=--search_path%3Dlegacy+-cstatement_timeout%3D5000"
            "&connect_timeout=5"
        ),
    ],
)
def test_with_search_path_preserves_existing_query_params(query):
    schema = "test_agrivibe_0123456789ab"
    base_url = f"postgresql://user:pw@127.0.0.1:5433/agrivibe_test?{query}"

    scoped = with_search_path(base_url, schema)
    params = parse_qsl(urlsplit(scoped).query, keep_blank_values=True)
    param_dict = dict(params)
    options_value = param_dict["options"]

    assert sum(1 for key, _ in params if key == "options") == 1
    assert param_dict["sslmode"] == "disable"
    assert param_dict["connect_timeout"] == "5"
    assert "statement_timeout=5000" in options_value
    assert options_value.count("search_path=") == 1
    assert f"-csearch_path={schema}" in options_value
    assert "search_path=public" not in options_value
    assert "search_path=other" not in options_value
    assert "search_path=legacy" not in options_value


@pytest.mark.parametrize(
    "bad_schema",
    [
        "public",
        "pg_catalog",
        "agrivibe",
        "test_agrivibe_",
        "test_agrivibe_12345",
        "test_agrivibe_0123456789AB",
        "test_agrivibe_0123456789ag",
        "test_agrivibe_0123456789ab; DROP SCHEMA public;",
        "other_prefix_0123456789ab",
    ],
)
def test_cleanup_guard_rejects_public_and_non_fixture_schemas(bad_schema):
    with pytest.raises(ValueError, match="non-fixture schema"):
        validate_test_schema_name(bad_schema)
    with pytest.raises(ValueError, match="non-fixture schema"):
        with_search_path("postgresql://user:pw@127.0.0.1:5433/agrivibe_test", bad_schema)


@pytest.mark.postgres
def test_postgres_fixture_skips_when_test_database_url_unset(postgres_schema_url):
    """Smoke check for the postgres marker & fixture; Phase 2.4b–d add real persistence tests."""
    assert "search_path=test_agrivibe_" in postgres_schema_url

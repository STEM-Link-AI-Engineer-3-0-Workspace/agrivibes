"""Unit tests for Case 4 Phase 3.3b.2a: Cognito authentication configuration and validation."""

import base64

import pytest
from pydantic import SecretStr, ValidationError

from agrivibe.config import Settings

_TEST_ENC_KEY_1 = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")
_TEST_ENC_KEY_0 = base64.urlsafe_b64encode(bytes(range(32, 64))).decode("ascii")

_BASE_REQUIRED = {
    "_env_file": None,
    "openai_api_key": "test-openai-key",
    "pinecone_api_key": "test-pinecone-key",
}

_VALID_AUTH_ENABLED = {
    **_BASE_REQUIRED,
    "database_url": "postgresql://agrivibe:test-db-pw@127.0.0.1:5432/agrivibe",
    "auth_enabled": True,
    "cognito_region": "ap-southeast-2",
    "cognito_user_pool_id": "ap-southeast-2_TestPool1",
    "cognito_client_id": "test-client-id-123",
    "cognito_domain": "https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
    "cognito_redirect_uri": "http://localhost:8000/auth/callback",
    "auth_public_origin": "http://localhost:8000",
    "auth_frontend_url": "http://localhost:7860",
    "auth_cookie_secure": False,
    "auth_cookie_same_site": "lax",
    "auth_session_max_age": 3600,
    "auth_transaction_ttl": 600,
    "auth_encryption_key_id": "k1",
    "auth_encryption_key": _TEST_ENC_KEY_1,
}


def test_auth_disabled_works_without_cognito_settings(monkeypatch):
    for env_var in (
        "AUTH_ENABLED",
        "COGNITO_REGION",
        "COGNITO_USER_POOL_ID",
        "COGNITO_CLIENT_ID",
        "COGNITO_CLIENT_SECRET",
        "COGNITO_DOMAIN",
        "COGNITO_REDIRECT_URI",
        "DATABASE_URL",
        "AUTH_ENCRYPTION_KEY_ID",
        "AUTH_ENCRYPTION_KEY",
        "AUTH_ENCRYPTION_PREVIOUS_KEYS",
    ):
        monkeypatch.delenv(env_var, raising=False)

    settings = Settings(**_BASE_REQUIRED)

    assert settings.auth_enabled is False
    assert settings.database_url is None
    assert settings.auth_encryption_key_id is None
    assert settings.auth_encryption_key is None
    assert settings.auth_encryption_previous_keys is None
    assert settings.cognito_region is None
    assert settings.cognito_user_pool_id is None
    assert settings.cognito_client_id is None
    assert settings.cognito_client_secret is None
    assert settings.cognito_domain is None
    assert settings.cognito_redirect_uri is None
    assert settings.auth_public_origin == "http://localhost:8000"
    assert settings.auth_frontend_url == "http://localhost:7860"
    assert settings.auth_cookie_name == "agrivibe_session"
    assert settings.auth_cookie_secure is False
    assert settings.auth_cookie_same_site == "lax"
    assert settings.auth_session_max_age == 3600
    assert settings.auth_transaction_ttl == 600


def test_auth_enabled_accepts_public_client_without_secret():
    settings = Settings(**_VALID_AUTH_ENABLED)
    assert settings.auth_enabled is True
    assert settings.cognito_client_secret is None

    # Blank secret string from .env is normalized to None for public clients.
    settings_blank = Settings(**{**_VALID_AUTH_ENABLED, "cognito_client_secret": "   "})
    assert settings_blank.cognito_client_secret is None


def test_auth_enabled_accepts_confidential_client_secret_and_masks_it():
    raw_secret = "super-confidential-cognito-secret-999"
    settings = Settings(**{**_VALID_AUTH_ENABLED, "cognito_client_secret": raw_secret})

    assert isinstance(settings.cognito_client_secret, SecretStr)
    assert settings.cognito_client_secret.get_secret_value() == raw_secret
    assert raw_secret not in repr(settings.cognito_client_secret)
    assert raw_secret not in str(settings.cognito_client_secret)
    assert raw_secret not in repr(settings)
    assert raw_secret not in str(settings)
    assert raw_secret not in settings.model_dump_json()


@pytest.mark.parametrize(
    ("missing_field", "expected_env"),
    [
        ("database_url", "DATABASE_URL"),
        ("cognito_region", "COGNITO_REGION"),
        ("cognito_user_pool_id", "COGNITO_USER_POOL_ID"),
        ("cognito_client_id", "COGNITO_CLIENT_ID"),
        ("cognito_domain", "COGNITO_DOMAIN"),
        ("cognito_redirect_uri", "COGNITO_REDIRECT_URI"),
        ("auth_encryption_key_id", "AUTH_ENCRYPTION_KEY_ID"),
        ("auth_encryption_key", "AUTH_ENCRYPTION_KEY"),
    ],
)
def test_auth_enabled_rejects_missing_required_cognito_fields(missing_field, expected_env):
    config = dict(_VALID_AUTH_ENABLED)
    config[missing_field] = None
    with pytest.raises(ValidationError, match=expected_env):
        Settings(**config)

    config[missing_field] = "   "
    with pytest.raises(ValidationError, match=expected_env):
        Settings(**config)


def test_http_cognito_domain_is_rejected():
    with pytest.raises(ValidationError, match="COGNITO_DOMAIN must use https://"):
        Settings(
            **{
                **_VALID_AUTH_ENABLED,
                "cognito_domain": "http://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
            }
        )


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"auth_public_origin": "not-a-url"}, "AUTH_PUBLIC_ORIGIN"),
        ({"auth_public_origin": "ftp://localhost:8000"}, "AUTH_PUBLIC_ORIGIN"),
        ({"auth_frontend_url": "not-a-url"}, "AUTH_FRONTEND_URL"),
        ({"cognito_redirect_uri": "http://localhost:8000"}, "callback path"),
        ({"cognito_redirect_uri": "http://localhost:8000/auth/callback#frag"}, "fragment"),
        ({"cognito_redirect_uri": "http://localhost:9000/auth/callback"}, "must match AUTH_PUBLIC_ORIGIN"),
        (
            {
                "auth_public_origin": "http://localhost:8000",
                "auth_frontend_url": "http://127.0.0.1:7860",
            },
            "same local hostname",
        ),
        (
            {
                "auth_public_origin": "http://localhost:8000",
                "auth_frontend_url": "https://remote.example.com",
            },
            "same local hostname",
        ),
        ({"auth_public_origin": "http://user:secret-pass@localhost:8000"}, "embedded credentials"),
        ({"auth_frontend_url": "http://user:secret-pass@localhost:7860"}, "embedded credentials"),
        (
            {"cognito_domain": "https://user:secret-pass@agrivibe.auth.ap-southeast-2.amazoncognito.com"},
            "embedded credentials",
        ),
        ({"auth_public_origin": "http://localhost:8000/api"}, "must not include a URL path"),
        ({"auth_frontend_url": "http://localhost:7860/app"}, "must not include a URL path"),
        ({"auth_frontend_url": "http://localhost:7860?next=evil"}, "query parameters"),
        ({"auth_public_origin": "http://bad_host!:8000"}, "valid hostname"),
        ({"auth_frontend_url": "http://bad host:7860"}, "valid URL"),
        ({"auth_public_origin": "http://localhost:0"}, "valid port"),
        ({"auth_public_origin": "http://localhost:"}, "valid port"),
        ({"auth_public_origin": "http://localhost:/"}, "valid port"),
        ({"auth_public_origin": "http://[::1]:/"}, "valid port"),
        ({"auth_public_origin": "http://localhost:99999"}, "valid URL"),
        (
            {
                "auth_public_origin": "http://agrivibe.example.com",
                "cognito_redirect_uri": "http://agrivibe.example.com/auth/callback",
                "auth_frontend_url": "https://agrivibe.example.com",
                "auth_cookie_secure": True,
            },
            "must use https://",
        ),
        (
            {
                "auth_public_origin": "https://agrivibe.example.com",
                "cognito_redirect_uri": "https://agrivibe.example.com/auth/callback",
                "auth_frontend_url": "https://agrivibe.example.com",
                "auth_cookie_secure": False,
            },
            "AUTH_COOKIE_SECURE=true",
        ),
    ],
)
def test_invalid_or_inconsistent_auth_urls_are_rejected(overrides, expected_error):
    with pytest.raises(ValidationError, match=expected_error):
        Settings(**{**_VALID_AUTH_ENABLED, **overrides})


def test_production_https_configuration_is_accepted():
    settings = Settings(
        **{
            **_VALID_AUTH_ENABLED,
            "auth_public_origin": "https://agrivibe.example.com",
            "cognito_redirect_uri": "https://agrivibe.example.com/auth/callback",
            "auth_frontend_url": "https://agrivibe.example.com",
            "auth_cookie_secure": True,
            "auth_cookie_same_site": "Lax",
        }
    )
    assert settings.auth_cookie_same_site == "lax"
    assert settings.auth_cookie_secure is True


def test_invalid_same_site_and_insecure_same_site_none_are_rejected():
    with pytest.raises(ValidationError):
        Settings(**{**_BASE_REQUIRED, "auth_cookie_same_site": "invalid"})

    with pytest.raises(ValidationError, match="AUTH_COOKIE_SECURE=true"):
        Settings(**{**_BASE_REQUIRED, "auth_cookie_same_site": "none", "auth_cookie_secure": False})

    valid_none = Settings(**{**_BASE_REQUIRED, "auth_cookie_same_site": "None", "auth_cookie_secure": True})
    assert valid_none.auth_cookie_same_site == "none"


@pytest.mark.parametrize("bad_ttl", [0, -1, -600])
def test_non_positive_session_and_transaction_ttls_are_rejected(bad_ttl):
    with pytest.raises(ValidationError):
        Settings(**{**_BASE_REQUIRED, "auth_session_max_age": bad_ttl})

    with pytest.raises(ValidationError):
        Settings(**{**_BASE_REQUIRED, "auth_transaction_ttl": bad_ttl})


def test_validation_error_never_exposes_client_secret():
    raw_secret = "do-not-leak-this-secret-42"
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            **{
                **_VALID_AUTH_ENABLED,
                "cognito_client_secret": raw_secret,
                "cognito_domain": "http://insecure.example.com",
            }
        )
    assert raw_secret not in str(exc_info.value)


def test_local_127_0_0_1_pair_is_accepted_and_url_credentials_are_not_leaked():
    settings = Settings(
        **{
            **_VALID_AUTH_ENABLED,
            "auth_public_origin": "http://127.0.0.1:8000",
            "cognito_redirect_uri": "http://127.0.0.1:8000/auth/callback",
            "auth_frontend_url": "http://127.0.0.1:7860",
        }
    )
    assert settings.auth_public_origin == "http://127.0.0.1:8000"
    assert settings.auth_frontend_url == "http://127.0.0.1:7860"

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            **{
                **_VALID_AUTH_ENABLED,
                "auth_public_origin": "http://alice:super-url-secret@localhost:8000",
            }
        )
    assert "embedded credentials" in str(exc_info.value)
    assert "super-url-secret" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("valid_name", "secure"),
    [
        ("agrivibe_session", False),
        ("__Host-agrivibe_session", True),
        ("__Secure-session.v1", True),
    ],
)
def test_valid_auth_cookie_names_are_accepted(valid_name, secure):
    settings = Settings(**{**_BASE_REQUIRED, "auth_cookie_name": valid_name, "auth_cookie_secure": secure})
    assert settings.auth_cookie_name == valid_name
    assert settings.auth_cookie_secure is secure


@pytest.mark.parametrize("prefixed_name", ["__Host-agrivibe_session", "__Secure-session.v1"])
def test_prefixed_cookie_names_require_secure_cookie(prefixed_name):
    with pytest.raises(ValidationError, match="AUTH_COOKIE_SECURE=true"):
        Settings(**{**_BASE_REQUIRED, "auth_cookie_name": prefixed_name, "auth_cookie_secure": False})


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "bad name",
        "bad;name",
        "bad=name",
        "bad,name",
        "bad/name",
        "bad:name",
        'bad"name',
        r"bad\name",
    ],
)
def test_invalid_auth_cookie_names_are_rejected(bad_name):
    with pytest.raises(ValidationError, match="AUTH_COOKIE_NAME"):
        Settings(**{**_BASE_REQUIRED, "auth_cookie_name": bad_name})


# --- Encryption key configuration tests ---


def test_valid_active_and_previous_encryption_keys_are_accepted_and_masked():
    prev_json = f'{{"k0": "{_TEST_ENC_KEY_0}"}}'
    settings = Settings(
        **{
            **_VALID_AUTH_ENABLED,
            "auth_encryption_previous_keys": prev_json,
        }
    )
    assert settings.auth_encryption_key_id == "k1"
    assert isinstance(settings.auth_encryption_key, SecretStr)
    assert isinstance(settings.auth_encryption_previous_keys, SecretStr)
    assert _TEST_ENC_KEY_1 not in repr(settings)
    assert _TEST_ENC_KEY_0 not in repr(settings)
    assert _TEST_ENC_KEY_1 not in settings.model_dump_json()
    assert _TEST_ENC_KEY_0 not in settings.model_dump_json()


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"auth_encryption_key": "not!valid@base64"}, "AUTH_ENCRYPTION_KEY"),
        (
            {"auth_encryption_key": base64.urlsafe_b64encode(b"too-short-key").decode("ascii")},
            "32 bytes",
        ),
        ({"auth_encryption_previous_keys": "{not-valid-json"}, "valid JSON"),
        (
            {
                "auth_encryption_previous_keys": f'{{"k0": "{base64.urlsafe_b64encode(b"short").decode("ascii")}"}}'
            },
            "32 bytes",
        ),
        (
            {
                "auth_encryption_previous_keys": f'{{"k0": "{_TEST_ENC_KEY_0}", "k0": "{_TEST_ENC_KEY_1}"}}'
            },
            "Duplicate key ID",
        ),
        (
            {"auth_encryption_previous_keys": f'{{"k1": "{_TEST_ENC_KEY_0}"}}'},
            "must not conflict",
        ),
    ],
)
def test_invalid_encryption_key_configs_are_rejected_without_leaking_secrets(overrides, expected_error):
    with pytest.raises(ValidationError, match=expected_error) as exc_info:
        Settings(**{**_VALID_AUTH_ENABLED, **overrides})
    err = str(exc_info.value)
    assert _TEST_ENC_KEY_1 not in err
    assert _TEST_ENC_KEY_0 not in err


@pytest.mark.parametrize(
    "valid_db_url",
    [
        "postgresql://agrivibe:pw@postgres:5432/agrivibe",
        "postgres://agrivibe:pw@127.0.0.1:5432/agrivibe?sslmode=disable",
        "postgresql://agrivibe:pw@[::1]:5432/agrivibe",
        "postgresql://agrivibe:pw@db.example.com/agrivibe",
    ],
)
def test_auth_enabled_accepts_valid_postgres_database_urls(valid_db_url):
    settings = Settings(**{**_VALID_AUTH_ENABLED, "database_url": valid_db_url})
    assert settings.database_url is not None


@pytest.mark.parametrize(
    ("bad_db_url", "expected_error"),
    [
        ("sqlite:///agrivibe.db", "postgres:// or postgresql://"),
        ("mysql://dbuser:super-db-secret@localhost:3306/agrivibe", "postgres:// or postgresql://"),
        ("postgresql://dbuser:super-db-secret@localhost:99999/agrivibe", "valid PostgreSQL"),
        ("postgresql://dbuser:super-db-secret@localhost:0/agrivibe", "valid port"),
        ("postgresql://dbuser:super-db-secret@localhost:/agrivibe", "valid host and port"),
        ("postgresql://dbuser:super-db-secret@:5432/agrivibe", "valid hostname"),
        ("postgresql://dbuser:super-db-secret@localhost:5432", "valid database name"),
        ("postgresql://dbuser:super-db-secret@localhost:5432/", "valid database name"),
        ("postgresql://dbuser:super-db-secret@localhost:5432//agrivibe", "valid database name"),
        ("postgresql://dbuser:super-db-secret@localhost:5432///agrivibe", "valid database name"),
        ("postgresql://dbuser:super-db-secret@localhost:5432/agrivibe/extra", "valid database name"),
        ("postgresql://dbuser:super-db-secret@localhost:5432/agrivibe#frag", "fragment"),
    ],
)
def test_auth_enabled_rejects_invalid_database_urls_without_leaking_credentials(bad_db_url, expected_error):
    with pytest.raises(ValidationError, match=expected_error) as exc_info:
        Settings(**{**_VALID_AUTH_ENABLED, "database_url": bad_db_url})
    err = str(exc_info.value)
    assert "super-db-secret" not in err
    assert "dbuser" not in err

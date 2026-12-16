"""Offline unit tests for Case 4 Phase 3.3b.2b-1: PKCE, Cognito token client, async JWKS, and ID token verification."""

import asyncio
import base64
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

from agrivibe.auth.cognito import (
    CognitoJWKSError,
    CognitoJWKSClient,
    CognitoTokenExchangeError,
    CognitoTokenVerificationError,
    build_authorize_url,
    cognito_issuer_url,
    cognito_jwks_url,
    exchange_authorization_code,
    verify_id_token,
)
from agrivibe.auth.pkce import (
    compute_s256_challenge,
    generate_code_verifier,
    generate_nonce,
    generate_opaque_token,
    generate_state,
    hash_token,
)
from agrivibe.config import Settings

REGION = "ap-southeast-2"
POOL_ID = "ap-southeast-2_TestPool1"
CLIENT_ID = "test-client-id-123"
DOMAIN = "https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com"
REDIRECT_URI = "http://localhost:8000/auth/callback"
ISSUER = cognito_issuer_url(REGION, POOL_ID)
JWKS_URL = cognito_jwks_url(REGION, POOL_ID)


def _make_settings(*, client_secret: str | None = None) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-openai-key",
        pinecone_api_key="test-pinecone-key",
        database_url="postgresql://agrivibe:test-pw@127.0.0.1:5432/agrivibe",
        auth_enabled=True,
        cognito_region=REGION,
        cognito_user_pool_id=POOL_ID,
        cognito_client_id=CLIENT_ID,
        cognito_client_secret=client_secret,
        cognito_domain=DOMAIN,
        cognito_redirect_uri=REDIRECT_URI,
        auth_public_origin="http://localhost:8000",
        auth_frontend_url="http://localhost:7860",
        auth_encryption_key_id="k1",
        auth_encryption_key=base64.urlsafe_b64encode(bytes(range(32))).decode("ascii"),
    )


def _generate_rsa_keypair(kid: str = "kid-1"):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return private_key, public_jwk


def _sign_id_token(private_key, *, kid: str = "kid-1", claims_overrides: dict | None = None, headers_overrides: dict | None = None) -> str:
    now = int(time.time())
    claims: dict = {
        "sub": "cognito-sub-farmer-001",
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "token_use": "id",
        "nonce": "expected-nonce-123",
        "iat": now - 10,
        "exp": now + 3600,
        "email": "farmer@example.com",
        "name": "Nimal",
        "cognito:username": "nimal",
    }
    if claims_overrides:
        for k, v in claims_overrides.items():
            if v is None:
                claims.pop(k, None)
            else:
                claims[k] = v
    headers = {"kid": kid}
    if headers_overrides:
        for k, v in headers_overrides.items():
            if v is None:
                headers.pop(k, None)
            else:
                headers[k] = v
    return jwt.encode(claims, private_key, algorithm="RS256", headers=headers)


# --- PKCE and cryptographic helper tests ---


def test_pkce_matches_official_rfc_7636_s256_test_vector():
    # Official RFC 7636 Appendix B test vector.
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    expected_challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert compute_s256_challenge(verifier) == expected_challenge


def test_pkce_verifier_generation_and_validation():
    v1 = generate_code_verifier()
    v2 = generate_code_verifier()
    assert v1 != v2
    assert 43 <= len(v1) <= 128
    challenge = compute_s256_challenge(v1)
    assert "=" not in challenge
    assert len(challenge) == 43  # 32-byte SHA-256 base64url without padding


@pytest.mark.parametrize(
    "bad_verifier",
    [
        "",
        "short-verifier",
        "a" * 42,
        "a" * 129,
        "a" * 42 + "!",
        "a" * 42 + " ",
        "a" * 42 + "/",
        "a" * 42 + "=",
    ],
)
def test_pkce_rejects_invalid_verifiers(bad_verifier):
    with pytest.raises(ValueError, match="Invalid PKCE code_verifier"):
        compute_s256_challenge(bad_verifier)


def test_state_nonce_opaque_token_and_hashing():
    assert generate_state() != generate_state()
    assert generate_nonce() != generate_nonce()
    tok1 = generate_opaque_token()
    tok2 = generate_opaque_token()
    assert tok1 != tok2
    assert len(tok1) >= 32

    h1 = hash_token("sample-token")
    assert h1 == hash_token("sample-token")
    assert h1 != hash_token("different-token")
    assert len(h1) == 64

    with pytest.raises(ValueError):
        hash_token("")


# --- Authorization URL tests ---


def test_build_authorize_url_uses_configured_domain_and_pkce_s256():
    settings = _make_settings()
    url = build_authorize_url(
        settings,
        state="state-abc+123",
        nonce="nonce-xyz/456",
        code_challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
    )
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)

    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == f"{DOMAIN}/oauth2/authorize"
    assert params == {
        "response_type": ["code"],
        "client_id": [CLIENT_ID],
        "redirect_uri": [REDIRECT_URI],
        "scope": ["openid email profile"],
        "state": ["state-abc+123"],
        "nonce": ["nonce-xyz/456"],
        "code_challenge": ["E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"],
        "code_challenge_method": ["S256"],
    }


def test_build_authorize_url_rejects_empty_params():
    settings = _make_settings()
    with pytest.raises(ValueError):
        build_authorize_url(settings, state="", nonce="n", code_challenge="c")
    with pytest.raises(ValueError):
        build_authorize_url(settings, state="s", nonce=" ", code_challenge="c")
    with pytest.raises(ValueError):
        build_authorize_url(settings, state="s", nonce="n", code_challenge="")


# --- Authorization code exchange tests ---


def test_exchange_authorization_code_public_client():
    verifier = generate_code_verifier()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id_token": "header.payload.signature",
                "access_token": "access-tok",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await exchange_authorization_code(
                _make_settings(client_secret=None),
                code="auth-code-123",
                code_verifier=verifier,
                http_client=client,
            )

    result = asyncio.run(run())
    assert result.id_token == "header.payload.signature"
    assert result.access_token == "access-tok"
    assert result.expires_in == 3600
    assert "header.payload.signature" not in repr(result)
    assert "access-tok" not in repr(result)

    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == f"{DOMAIN}/oauth2/token"
    assert "authorization" not in {k.lower() for k in req.headers}
    body = parse_qs(req.content.decode("utf-8"))
    assert body == {
        "grant_type": ["authorization_code"],
        "client_id": [CLIENT_ID],
        "code": ["auth-code-123"],
        "redirect_uri": [REDIRECT_URI],
        "code_verifier": [verifier],
    }


def test_exchange_authorization_code_confidential_client_uses_basic_auth_and_pkce():
    verifier = generate_code_verifier()
    secret = "confidential-client-secret-789"
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"id_token": "id-tok-secret", "token_type": "Bearer"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await exchange_authorization_code(
                _make_settings(client_secret=secret),
                code="auth-code-456",
                code_verifier=verifier,
                http_client=client,
            )

    result = asyncio.run(run())
    assert result.id_token == "id-tok-secret"

    req = captured[0]
    expected_basic = base64.b64encode(f"{CLIENT_ID}:{secret}".encode()).decode("ascii")
    assert req.headers["Authorization"] == f"Basic {expected_basic}"
    body = parse_qs(req.content.decode("utf-8"))
    assert body["code_verifier"] == [verifier]
    assert "client_secret" not in body


@pytest.mark.parametrize(
    ("response_factory", "expected_msg"),
    [
        (
            lambda _req: httpx.Response(400, text='{"error":"invalid_grant","secret_echo":"leak-me-123"}'),
            "HTTP 400",
        ),
        (lambda _req: httpx.Response(200, text="not-json-body-leak-me-123"), "invalid JSON"),
        (lambda _req: httpx.Response(200, json=["not", "a", "dict"]), "malformed response"),
        (lambda _req: httpx.Response(200, json={"access_token": "only-access"}), "missing valid id_token"),
        (lambda _req: httpx.Response(200, json={"id_token": "ok", "expires_in": -5}), "malformed expires_in"),
    ],
)
def test_exchange_authorization_code_error_handling_without_leakage(response_factory, expected_msg):
    verifier = generate_code_verifier()
    secret = "super-secret-xyz"

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(response_factory)) as client:
            await exchange_authorization_code(
                _make_settings(client_secret=secret),
                code="secret-auth-code-999",
                code_verifier=verifier,
                http_client=client,
            )

    with pytest.raises(CognitoTokenExchangeError, match=expected_msg) as exc_info:
        asyncio.run(run())
    err = str(exc_info.value)
    assert "leak-me-123" not in err
    assert secret not in err
    assert "secret-auth-code-999" not in err
    assert verifier not in err


def test_exchange_authorization_code_timeout_and_no_silent_retry():
    verifier = generate_code_verifier()
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await exchange_authorization_code(
                _make_settings(),
                code="code-1",
                code_verifier=verifier,
                http_client=client,
                timeout=1.0,
            )

    with pytest.raises(CognitoTokenExchangeError, match="timed out"):
        asyncio.run(run())
    assert calls == 1


# --- Async JWKS client tests ---


def test_jwks_client_caches_expires_and_refreshes_once_on_unknown_kid():
    _, jwk1 = _generate_rsa_keypair("kid-1")
    _, jwk2 = _generate_rsa_keypair("kid-2")
    current_time = [1000.0]
    fetch_count = 0
    active_keys = [jwk1]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        assert str(request.url) == JWKS_URL
        fetch_count += 1
        return httpx.Response(200, json={"keys": list(active_keys)})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient.from_settings(
                _make_settings(),
                http_client=client,
                ttl_seconds=60.0,
                unknown_kid_refresh_cooldown_seconds=10.0,
                clock=lambda: current_time[0],
            )
            # First fetch caches kid-1.
            key1 = await jwks.get_signing_key("kid-1")
            assert key1.key_id == "kid-1"
            assert fetch_count == 1

            # Cache hit within TTL does not refetch.
            current_time[0] += 5.0
            await jwks.get_signing_key("kid-1")
            assert fetch_count == 1

            # Key rotation: unknown kid-2 after cooldown triggers a single refresh.
            active_keys.append(jwk2)
            current_time[0] += 15.0
            key2 = await jwks.get_signing_key("kid-2")
            assert key2.key_id == "kid-2"
            assert fetch_count == 2

            # Unknown kid within cooldown does NOT endlessly retry Cognito.
            with pytest.raises(CognitoJWKSError, match="not found"):
                await jwks.get_signing_key("kid-missing")
            assert fetch_count == 2

            # After TTL expires, next lookup refreshes.
            current_time[0] += 70.0
            await jwks.get_signing_key("kid-1")
            assert fetch_count == 3

    asyncio.run(run())


def test_jwks_client_serializes_concurrent_refreshes():
    _, jwk1 = _generate_rsa_keypair("kid-1")
    fetch_count = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        await asyncio.sleep(0.02)
        return httpx.Response(200, json={"keys": [jwk1]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient(region=REGION, user_pool_id=POOL_ID, http_client=client)
            keys = await asyncio.gather(*(jwks.get_signing_key("kid-1") for _ in range(5)))
            assert all(k.key_id == "kid-1" for k in keys)

    asyncio.run(run())
    assert fetch_count == 1


def test_jwks_client_rejects_malformed_network_and_unsupported_keys():
    ec_priv = ec.generate_private_key(ec.SECP256R1())
    ec_jwk = json.loads(ECAlgorithm.to_jwk(ec_priv.public_key()))
    ec_jwk.update({"kid": "kid-ec", "use": "sig", "alg": "ES256"})

    cases = [
        (lambda _r: httpx.Response(500, text="server error"), "HTTP 500"),
        (lambda _r: httpx.Response(200, text="not-json"), "invalid JSON"),
        (lambda _r: httpx.Response(200, json={"keys": []}), "no keys"),
        (lambda _r: httpx.Response(200, json={"keys": [ec_jwk]}), "no supported RS256"),
        (lambda _r: httpx.Response(200, json={"keys": [{"kid": "bad", "kty": "RSA", "n": "bad"}]}), "malformed RSA"),
    ]

    for handler, match in cases:
        async def run_case(h=handler):
            async with httpx.AsyncClient(transport=httpx.MockTransport(h)) as client:
                jwks = CognitoJWKSClient(region=REGION, user_pool_id=POOL_ID, http_client=client)
                await jwks.get_signing_key("kid-1")

        with pytest.raises(CognitoJWKSError, match=match):
            asyncio.run(run_case())

    def fail_network(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    async def run_net():
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_network)) as client:
            jwks = CognitoJWKSClient(region=REGION, user_pool_id=POOL_ID, http_client=client)
            await jwks.get_signing_key("kid-1")

    with pytest.raises(CognitoJWKSError, match="request failed"):
        asyncio.run(run_net())


# --- ID token verification tests ---


def _run_verify(token: str, jwks_keys: list[dict], *, expected_nonce: str = "expected-nonce-123"):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"keys": jwks_keys})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient.from_settings(_make_settings(), http_client=client)
            return await verify_id_token(
                token,
                settings=_make_settings(),
                expected_nonce=expected_nonce,
                jwks_client=jwks,
            )

    return asyncio.run(run())


def test_verify_id_token_accepts_valid_cognito_id_token():
    priv, pub_jwk = _generate_rsa_keypair("kid-1")
    token = _sign_id_token(priv, kid="kid-1")

    verified = _run_verify(token, [pub_jwk])

    assert verified.sub == "cognito-sub-farmer-001"
    assert verified.iss == ISSUER
    assert verified.aud == CLIENT_ID
    assert verified.nonce == "expected-nonce-123"
    assert verified.email == "farmer@example.com"
    assert verified.name == "Nimal"
    assert verified.cognito_username == "nimal"


def test_verify_id_token_ignores_untrusted_jku_header():
    priv, pub_jwk = _generate_rsa_keypair("kid-1")
    token = _sign_id_token(priv, kid="kid-1", headers_overrides={"jku": "https://attacker.invalid/jwks.json"})
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json={"keys": [pub_jwk]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient.from_settings(_make_settings(), http_client=client)
            return await verify_id_token(
                token,
                settings=_make_settings(),
                expected_nonce="expected-nonce-123",
                jwks_client=jwks,
            )

    verified = asyncio.run(run())
    assert verified.sub == "cognito-sub-farmer-001"
    assert requested_urls == [JWKS_URL]


def test_verify_id_token_ignores_untrusted_x5u_header_and_rejects_crit_header():
    priv, pub_jwk = _generate_rsa_keypair("kid-1")
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json={"keys": [pub_jwk]})

    token_with_x5u = _sign_id_token(
        priv,
        kid="kid-1",
        headers_overrides={"x5u": "https://attacker.invalid/cert.pem"},
    )

    async def run_x5u():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient.from_settings(_make_settings(), http_client=client)
            return await verify_id_token(
                token_with_x5u,
                settings=_make_settings(),
                expected_nonce="expected-nonce-123",
                jwks_client=jwks,
            )

    verified = asyncio.run(run_x5u())
    assert verified.sub == "cognito-sub-farmer-001"
    assert requested_urls == [JWKS_URL]

    token_with_crit = _sign_id_token(
        priv,
        kid="kid-1",
        headers_overrides={"crit": ["x-custom"], "x-custom": "required"},
    )
    with pytest.raises(CognitoTokenVerificationError, match="crit"):
        _run_verify(token_with_crit, [pub_jwk])


def test_verify_id_token_enforces_aud_and_azp_rules():
    priv, pub_jwk = _generate_rsa_keypair("kid-1")

    # Multiple audiences with matching azp -> accepted.
    multi_aud_ok = _sign_id_token(
        priv,
        kid="kid-1",
        claims_overrides={"aud": [CLIENT_ID, "other-client"], "azp": CLIENT_ID},
    )
    verified = _run_verify(multi_aud_ok, [pub_jwk])
    assert verified.aud == CLIENT_ID

    # Single audience with matching azp -> accepted.
    single_aud_azp_ok = _sign_id_token(
        priv,
        kid="kid-1",
        claims_overrides={"aud": CLIENT_ID, "azp": CLIENT_ID},
    )
    assert _run_verify(single_aud_azp_ok, [pub_jwk]).aud == CLIENT_ID

    # Multiple audiences without azp -> rejected.
    multi_aud_no_azp = _sign_id_token(
        priv,
        kid="kid-1",
        claims_overrides={"aud": [CLIENT_ID, "other-client"]},
    )
    with pytest.raises(CognitoTokenVerificationError, match="azp"):
        _run_verify(multi_aud_no_azp, [pub_jwk])

    # Present azp that does not match client_id -> rejected (both single and multi aud).
    for aud_val in (CLIENT_ID, [CLIENT_ID, "other-client"]):
        bad_azp = _sign_id_token(
            priv,
            kid="kid-1",
            claims_overrides={"aud": aud_val, "azp": "other-client"},
        )
        with pytest.raises(CognitoTokenVerificationError, match="azp"):
            _run_verify(bad_azp, [pub_jwk])

    # Non-string element in aud list -> rejected.
    malformed_aud = _sign_id_token(
        priv,
        kid="kid-1",
        claims_overrides={"aud": [CLIENT_ID, 123], "azp": CLIENT_ID},
    )
    with pytest.raises(CognitoTokenVerificationError, match="audience|verification failed"):
        _run_verify(malformed_aud, [pub_jwk])


def test_verify_id_token_preserves_exact_subject_and_rejects_malformed_subject():
    priv, pub_jwk = _generate_rsa_keypair("kid-1")
    exact_sub = "AbC-123_MixedCase-Sub"
    token = _sign_id_token(priv, kid="kid-1", claims_overrides={"sub": exact_sub})
    assert _run_verify(token, [pub_jwk]).sub == exact_sub

    for bad_sub in (" leading-space", "trailing-space ", "inner space", "line\nbreak"):
        bad_token = _sign_id_token(priv, kid="kid-1", claims_overrides={"sub": bad_sub})
        with pytest.raises(CognitoTokenVerificationError, match="subject"):
            _run_verify(bad_token, [pub_jwk])


def test_jwks_validation_rejects_duplicate_kid_invalid_key_ops_and_contradictory_metadata():
    _, jwk1 = _generate_rsa_keypair("kid-dup")
    _, jwk2 = _generate_rsa_keypair("kid-dup")

    # Duplicate kid rejected.
    with pytest.raises(CognitoJWKSError, match="duplicate kid"):
        _run_jwks_lookup([jwk1, jwk2], "kid-dup")

    # Valid key_ops=["verify"] accepted.
    _, jwk_verify = _generate_rsa_keypair("kid-verify")
    jwk_verify["key_ops"] = ["verify"]
    assert _run_jwks_lookup([jwk_verify], "kid-verify").key_id == "kid-verify"

    # key_ops without "verify" (e.g. ["sign"] only) not accepted for verification.
    _, jwk_sign_only = _generate_rsa_keypair("kid-sign")
    jwk_sign_only["key_ops"] = ["sign"]
    with pytest.raises(CognitoJWKSError, match="no supported RS256"):
        _run_jwks_lookup([jwk_sign_only], "kid-sign")

    # Unknown key_ops operation rejected.
    _, jwk_unknown_op = _generate_rsa_keypair("kid-unknown-op")
    jwk_unknown_op["key_ops"] = ["verify", "unknown-operation"]
    with pytest.raises(CognitoJWKSError, match="unknown key_ops"):
        _run_jwks_lookup([jwk_unknown_op], "kid-unknown-op")

    # Duplicate key_ops values rejected.
    _, jwk_dup_op = _generate_rsa_keypair("kid-dup-op")
    jwk_dup_op["key_ops"] = ["verify", "verify"]
    with pytest.raises(CognitoJWKSError, match="duplicate key_ops"):
        _run_jwks_lookup([jwk_dup_op], "kid-dup-op")

    # Empty key_ops list rejected.
    _, jwk_empty_ops = _generate_rsa_keypair("kid-empty-ops")
    jwk_empty_ops["key_ops"] = []
    with pytest.raises(CognitoJWKSError, match="malformed key_ops"):
        _run_jwks_lookup([jwk_empty_ops], "kid-empty-ops")

    # Malformed key_ops (not a list of strings) rejected.
    _, jwk_bad_ops = _generate_rsa_keypair("kid-bad-ops")
    jwk_bad_ops["key_ops"] = "verify"
    with pytest.raises(CognitoJWKSError, match="malformed key_ops"):
        _run_jwks_lookup([jwk_bad_ops], "kid-bad-ops")

    # Contradictory use="sig" + key_ops=["encrypt"] rejected.
    _, jwk_contradict = _generate_rsa_keypair("kid-contradict")
    jwk_contradict["use"] = "sig"
    jwk_contradict["key_ops"] = ["encrypt"]
    with pytest.raises(CognitoJWKSError, match="contradictory"):
        _run_jwks_lookup([jwk_contradict], "kid-contradict")

    # Malformed use metadata rejected.
    _, jwk_bad_use = _generate_rsa_keypair("kid-bad-use")
    jwk_bad_use["use"] = "unknown"
    with pytest.raises(CognitoJWKSError, match="malformed key use"):
        _run_jwks_lookup([jwk_bad_use], "kid-bad-use")


def _run_jwks_lookup(keys: list[dict], kid: str):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"keys": keys}))
        ) as client:
            jwks = CognitoJWKSClient(region=REGION, user_pool_id=POOL_ID, http_client=client)
            return await jwks.get_signing_key(kid)

    return asyncio.run(run())


def test_jwks_concurrent_unknown_kid_cooldown_timeout_and_failed_refresh():
    _, jwk1 = _generate_rsa_keypair("kid-1")
    current_time = [1000.0]
    fetch_count = 0
    mode = ["ok"]

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        await asyncio.sleep(0.01)
        if mode[0] == "timeout":
            raise httpx.ReadTimeout("jwks timeout")
        if mode[0] == "error":
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json={"keys": [jwk1]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            jwks = CognitoJWKSClient(
                region=REGION,
                user_pool_id=POOL_ID,
                http_client=client,
                ttl_seconds=300.0,
                unknown_kid_refresh_cooldown_seconds=30.0,
                clock=lambda: current_time[0],
            )
            # Warm cache with kid-1.
            assert (await jwks.get_signing_key("kid-1")).key_id == "kid-1"
            assert fetch_count == 1

            # After cooldown, 4 concurrent unknown-kid requests trigger AT MOST ONE refresh.
            current_time[0] += 35.0
            results = await asyncio.gather(
                *(jwks.get_signing_key("kid-unknown") for _ in range(4)),
                return_exceptions=True,
            )
            assert all(isinstance(r, CognitoJWKSError) for r in results)
            assert fetch_count == 2

            # Within cooldown, another unknown kid does not refetch.
            current_time[0] += 5.0
            with pytest.raises(CognitoJWKSError, match="not found"):
                await jwks.get_signing_key("kid-still-unknown")
            assert fetch_count == 2

            # After cooldown, a failed refresh raises and never falls back to accepting the unknown kid.
            current_time[0] += 35.0
            mode[0] = "error"
            with pytest.raises(CognitoJWKSError, match="HTTP 503"):
                await jwks.get_signing_key("kid-after-error")
            assert fetch_count == 3

            # Timeout during refresh raises timeout error cleanly.
            mode[0] = "timeout"
            with pytest.raises(CognitoJWKSError, match="timed out"):
                await jwks.get_signing_key("kid-after-timeout")
            assert fetch_count == 4

            # Previously cached valid key still works without corruption.
            assert (await jwks.get_signing_key("kid-1")).key_id == "kid-1"

    asyncio.run(run())


def test_verify_id_token_rejects_invalid_signature_and_unknown_key():
    priv_good, pub_good = _generate_rsa_keypair("kid-1")
    priv_other, _ = _generate_rsa_keypair("kid-1")

    bad_sig_token = _sign_id_token(priv_other, kid="kid-1")
    with pytest.raises(CognitoTokenVerificationError, match="verification failed"):
        _run_verify(bad_sig_token, [pub_good])

    unknown_kid_token = _sign_id_token(priv_good, kid="kid-unknown")
    with pytest.raises(CognitoTokenVerificationError, match="not found"):
        _run_verify(unknown_kid_token, [pub_good])


def test_verify_id_token_rejects_unsupported_algorithms_and_malformed_headers():
    _, pub_jwk = _generate_rsa_keypair("kid-1")
    now = int(time.time())
    base_claims = {
        "sub": "sub-1",
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "token_use": "id",
        "nonce": "expected-nonce-123",
        "iat": now - 5,
        "exp": now + 300,
    }

    hs256_token = jwt.encode(
        base_claims,
        "shared-secret-key-at-least-32-bytes-long",
        algorithm="HS256",
        headers={"kid": "kid-1"},
    )
    with pytest.raises(CognitoTokenVerificationError, match="RS256"):
        _run_verify(hs256_token, [pub_jwk])

    none_header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "kid": "kid-1"}).encode()).rstrip(b"=").decode()
    none_payload = base64.urlsafe_b64encode(json.dumps(base_claims).encode()).rstrip(b"=").decode()
    with pytest.raises(CognitoTokenVerificationError, match="RS256"):
        _run_verify(f"{none_header}.{none_payload}.", [pub_jwk])

    with pytest.raises(CognitoTokenVerificationError, match="Malformed JWT header"):
        _run_verify("not-a-jwt", [pub_jwk])

    priv, _ = _generate_rsa_keypair("kid-1")
    missing_kid = _sign_id_token(priv, headers_overrides={"kid": None})
    with pytest.raises(CognitoTokenVerificationError, match="kid"):
        _run_verify(missing_kid, [pub_jwk])


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"iss": "https://cognito-idp.us-east-1.amazonaws.com/wrong"}, "verification failed"),
        ({"aud": "wrong-client-id"}, "verification failed"),
        ({"token_use": "access"}, "token_use"),
        ({"exp": int(time.time()) - 120}, "verification failed"),
        ({"iat": int(time.time()) + 300}, "verification failed"),
        ({"iat": "not-a-timestamp"}, "verification failed"),
        ({"exp": None}, "verification failed"),
        ({"iat": None}, "verification failed"),
        ({"iss": None}, "verification failed"),
        ({"aud": None}, "verification failed"),
        ({"sub": None}, "verification failed"),
        ({"sub": "   "}, "subject"),
        ({"nonce": "wrong-nonce"}, "nonce mismatch"),
        ({"nonce": None}, "nonce mismatch"),
    ],
)
def test_verify_id_token_rejects_invalid_claims(overrides, expected_error):
    priv, pub_jwk = _generate_rsa_keypair("kid-1")
    token = _sign_id_token(priv, kid="kid-1", claims_overrides=overrides)
    with pytest.raises(CognitoTokenVerificationError, match=expected_error):
        _run_verify(token, [pub_jwk])

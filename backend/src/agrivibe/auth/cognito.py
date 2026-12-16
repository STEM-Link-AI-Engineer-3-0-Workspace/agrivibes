"""Amazon Cognito OAuth 2.0 authorization URL, code exchange, and async JWKS/ID-token verification.

Design notes for subsequent phases:
- Transaction storage (Phase 3.3b.2b-2) must store retrievable PKCE verifiers and nonces
  using authenticated encryption at rest in PostgreSQL (never plaintext, and no in-memory
  production fallback).
- Callback routing (Phase 3.3b.2b-3) must use a transaction-binding cookie compatible with
  cross-site Cognito GET redirects (SameSite=Lax by default) and validate state + cookie
  binding before processing OAuth errors or exchanging authorization codes.
"""

import asyncio
import hmac
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from jwt import PyJWK

from agrivibe.auth.pkce import validate_code_verifier
from agrivibe.config import Settings

DEFAULT_COGNITO_TIMEOUT_SECONDS = 10.0
DEFAULT_JWKS_TTL_SECONDS = 300.0
DEFAULT_UNKNOWN_KID_COOLDOWN_SECONDS = 30.0
DEFAULT_JWT_LEEWAY_SECONDS = 30
OIDC_SCOPE = "openid email profile"
_SIGNATURE_KEY_OPS = frozenset({"sign", "verify"})
_ENCRYPTION_KEY_OPS = frozenset({"encrypt", "decrypt", "wrapKey", "unwrapKey", "deriveKey", "deriveBits"})
_VALID_JWK_KEY_OPS = _SIGNATURE_KEY_OPS | _ENCRYPTION_KEY_OPS


class CognitoAuthError(Exception):
    """Base error for Cognito OAuth/OIDC operations (never includes secrets or raw tokens)."""


class CognitoTokenExchangeError(CognitoAuthError):
    """Raised when exchanging an authorization code at Cognito's token endpoint fails."""


class CognitoJWKSError(CognitoAuthError):
    """Raised when Cognito JWKS retrieval, parsing, or key lookup fails."""


class CognitoTokenVerificationError(CognitoAuthError):
    """Raised when a Cognito ID token fails header, signature, or claim verification."""


@dataclass(frozen=True)
class TokenExchangeResult:
    """Validated token response from Cognito `/oauth2/token` (tokens masked in repr)."""

    id_token: str
    access_token: str | None = None
    token_type: str = "Bearer"
    expires_in: int | None = None

    def __repr__(self) -> str:
        return (
            f"TokenExchangeResult(id_token='[REDACTED]', "
            f"access_token={'[REDACTED]' if self.access_token else None!r}, "
            f"token_type={self.token_type!r}, expires_in={self.expires_in!r})"
        )


@dataclass(frozen=True)
class VerifiedIDTokenClaims:
    """Verified claims extracted from a Cognito OIDC ID token."""

    sub: str
    iss: str
    aud: str
    exp: int
    iat: int
    nonce: str
    email: str | None = None
    name: str | None = None
    cognito_username: str | None = None


def _require_cognito_endpoints(settings: Settings) -> tuple[str, str, str, str, str]:
    """Return validated (region, user_pool_id, client_id, cognito_domain, redirect_uri)."""
    region = settings.cognito_region
    user_pool_id = settings.cognito_user_pool_id
    client_id = settings.cognito_client_id
    domain = settings.cognito_domain
    redirect_uri = settings.cognito_redirect_uri
    if not (region and user_pool_id and client_id and domain and redirect_uri):
        raise CognitoAuthError("Cognito authentication settings are incomplete.")
    return region, user_pool_id, client_id, domain.rstrip("/"), redirect_uri


def cognito_issuer_url(region: str, user_pool_id: str) -> str:
    """Derive the exact expected Cognito OIDC issuer URL from region and user pool ID."""
    return f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"


def cognito_jwks_url(region: str, user_pool_id: str) -> str:
    """Derive the Cognito JWKS URL exclusively from configured region and user pool ID."""
    return f"{cognito_issuer_url(region, user_pool_id)}/.well-known/jwks.json"


def build_authorize_url(
    settings: Settings,
    *,
    state: str,
    nonce: str,
    code_challenge: str,
) -> str:
    """Build the Cognito Hosted UI OAuth 2.0 Authorization Code + PKCE (S256) URL."""
    _region, _pool_id, client_id, domain, redirect_uri = _require_cognito_endpoints(settings)
    if not isinstance(state, str) or not state.strip():
        raise ValueError("OAuth state must be a non-empty string.")
    if not isinstance(nonce, str) or not nonce.strip():
        raise ValueError("OIDC nonce must be a non-empty string.")
    if not isinstance(code_challenge, str) or not code_challenge.strip():
        raise ValueError("PKCE code_challenge must be a non-empty string.")

    query = urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": OIDC_SCOPE,
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    return f"{domain}/oauth2/authorize?{query}"


async def exchange_authorization_code(
    settings: Settings,
    *,
    code: str,
    code_verifier: str,
    http_client: httpx.AsyncClient,
    timeout: float = DEFAULT_COGNITO_TIMEOUT_SECONDS,
) -> TokenExchangeResult:
    """Exchange an authorization code for tokens at Cognito `/oauth2/token`.

    Supports both public PKCE clients (no client secret) and confidential clients
    (HTTP Basic authentication with client_id and client_secret, still sending PKCE).
    Never silently retries or includes secrets/tokens/bodies in raised exceptions.
    """
    _region, _pool_id, client_id, domain, redirect_uri = _require_cognito_endpoints(settings)
    if not isinstance(code, str) or not code.strip():
        raise CognitoTokenExchangeError("Authorization code must be a non-empty string.")
    try:
        validated_verifier = validate_code_verifier(code_verifier)
    except ValueError as error:
        raise CognitoTokenExchangeError("Invalid PKCE code_verifier.") from error

    token_url = f"{domain}/oauth2/token"
    form_data = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": validated_verifier,
    }
    auth = (
        httpx.BasicAuth(client_id, settings.cognito_client_secret.get_secret_value())
        if settings.cognito_client_secret is not None
        else None
    )

    try:
        response = await http_client.post(
            token_url,
            data=form_data,
            auth=auth,
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
    except httpx.TimeoutException:
        raise CognitoTokenExchangeError("Cognito token exchange timed out.") from None
    except httpx.HTTPError:
        raise CognitoTokenExchangeError("Cognito token exchange request failed.") from None

    if response.status_code != 200:
        raise CognitoTokenExchangeError(
            f"Cognito token exchange failed with HTTP {response.status_code}."
        )

    try:
        payload = response.json()
    except ValueError:
        raise CognitoTokenExchangeError("Cognito token exchange returned invalid JSON.") from None

    if not isinstance(payload, dict):
        raise CognitoTokenExchangeError("Cognito token exchange returned a malformed response.")

    id_token = payload.get("id_token")
    if not isinstance(id_token, str) or not id_token.strip():
        raise CognitoTokenExchangeError("Cognito token exchange response missing valid id_token.")

    access_token = payload.get("access_token")
    if access_token is not None and (not isinstance(access_token, str) or not access_token.strip()):
        raise CognitoTokenExchangeError("Cognito token exchange response contained malformed access_token.")

    token_type = payload.get("token_type", "Bearer")
    if not isinstance(token_type, str) or not token_type.strip():
        raise CognitoTokenExchangeError("Cognito token exchange response contained malformed token_type.")

    expires_in = payload.get("expires_in")
    if expires_in is not None and (isinstance(expires_in, bool) or not isinstance(expires_in, int) or expires_in <= 0):
        raise CognitoTokenExchangeError("Cognito token exchange response contained malformed expires_in.")

    return TokenExchangeResult(
        id_token=id_token,
        access_token=access_token,
        token_type=token_type,
        expires_in=expires_in,
    )


def _parse_rsa_signing_jwks(payload: Any) -> dict[str, PyJWK]:
    """Parse and validate a Cognito JWKS document, retaining only RS256-capable RSA signing keys."""
    if not isinstance(payload, dict):
        raise CognitoJWKSError("Cognito JWKS response is malformed.")
    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise CognitoJWKSError("Cognito JWKS response contains no keys.")

    seen_kids: set[str] = set()
    parsed_keys: dict[str, PyJWK] = {}
    for entry in raw_keys:
        if not isinstance(entry, dict):
            raise CognitoJWKSError("Cognito JWKS contains a malformed key entry.")

        kid = entry.get("kid")
        if not isinstance(kid, str) or not kid.strip():
            raise CognitoJWKSError("Cognito JWKS contains a key without a valid kid.")
        if kid in seen_kids:
            raise CognitoJWKSError("Cognito JWKS contains duplicate kid values.")
        seen_kids.add(kid)

        kty = entry.get("kty")
        if not isinstance(kty, str) or not kty.strip():
            raise CognitoJWKSError("Cognito JWKS contains a key with malformed kty metadata.")

        use = entry.get("use")
        if use is not None and (not isinstance(use, str) or use not in {"sig", "enc"}):
            raise CognitoJWKSError("Cognito JWKS contains malformed key use metadata.")

        alg = entry.get("alg")
        if alg is not None and (not isinstance(alg, str) or not alg.strip()):
            raise CognitoJWKSError("Cognito JWKS contains malformed key alg metadata.")

        key_ops = entry.get("key_ops")
        if key_ops is not None:
            if not isinstance(key_ops, list) or not key_ops or not all(isinstance(op, str) and op for op in key_ops):
                raise CognitoJWKSError("Cognito JWKS contains malformed key_ops metadata.")
            if any(op not in _VALID_JWK_KEY_OPS for op in key_ops):
                raise CognitoJWKSError("Cognito JWKS contains unknown key_ops operation.")
            if len(set(key_ops)) != len(key_ops):
                raise CognitoJWKSError("Cognito JWKS contains duplicate key_ops values.")
            if use == "sig" and any(op in _ENCRYPTION_KEY_OPS for op in key_ops):
                raise CognitoJWKSError("Cognito JWKS contains contradictory use and key_ops metadata.")
            if use == "enc" and any(op in _SIGNATURE_KEY_OPS for op in key_ops):
                raise CognitoJWKSError("Cognito JWKS contains contradictory use and key_ops metadata.")

        # Only accept RSA signing keys suitable for RS256 signature verification.
        if kty != "RSA":
            continue
        if use is not None and use != "sig":
            continue
        if alg is not None and alg != "RS256":
            continue
        if key_ops is not None and "verify" not in key_ops:
            continue

        try:
            jwk = PyJWK.from_dict(entry, algorithm="RS256")
        except Exception:  # noqa: BLE001 - reject malformed RSA JWK material safely
            raise CognitoJWKSError("Cognito JWKS contains a malformed RSA signing key.") from None

        parsed_keys[kid] = jwk

    if not parsed_keys:
        raise CognitoJWKSError("Cognito JWKS contains no supported RS256 RSA signing keys.")

    return parsed_keys


class CognitoJWKSClient:
    """Asynchronous, TTL-cached Cognito JWKS client backed by `httpx.AsyncClient`.

    - Derives JWKS URL exclusively from configured Cognito region and user pool ID.
    - Serializes refreshes with an `asyncio.Lock` to prevent concurrent refresh storms.
    - Refreshes at most once per cooldown window when an unknown `kid` is encountered.
    """

    def __init__(
        self,
        *,
        region: str,
        user_pool_id: str,
        http_client: httpx.AsyncClient,
        ttl_seconds: float = DEFAULT_JWKS_TTL_SECONDS,
        unknown_kid_refresh_cooldown_seconds: float = DEFAULT_UNKNOWN_KID_COOLDOWN_SECONDS,
        timeout: float = DEFAULT_COGNITO_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not region or not user_pool_id:
            raise ValueError("region and user_pool_id must be non-empty.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        if unknown_kid_refresh_cooldown_seconds < 0:
            raise ValueError("unknown_kid_refresh_cooldown_seconds must be non-negative.")
        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        self.jwks_url = cognito_jwks_url(region, user_pool_id)
        self._http_client = http_client
        self._ttl_seconds = ttl_seconds
        self._unknown_kid_cooldown = unknown_kid_refresh_cooldown_seconds
        self._timeout = timeout
        self._clock = clock
        self._lock = asyncio.Lock()
        self._keys: dict[str, PyJWK] = {}
        self._expires_at: float = 0.0
        self._last_refresh_at: float | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient,
        ttl_seconds: float = DEFAULT_JWKS_TTL_SECONDS,
        unknown_kid_refresh_cooldown_seconds: float = DEFAULT_UNKNOWN_KID_COOLDOWN_SECONDS,
        timeout: float = DEFAULT_COGNITO_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> "CognitoJWKSClient":
        region, user_pool_id, _client_id, _domain, _redirect_uri = _require_cognito_endpoints(settings)
        return cls(
            region=region,
            user_pool_id=user_pool_id,
            http_client=http_client,
            ttl_seconds=ttl_seconds,
            unknown_kid_refresh_cooldown_seconds=unknown_kid_refresh_cooldown_seconds,
            timeout=timeout,
            clock=clock,
        )

    async def _refresh(self, now: float) -> None:
        try:
            response = await self._http_client.get(
                self.jwks_url,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise CognitoJWKSError("Cognito JWKS request timed out.") from None
        except httpx.HTTPError:
            raise CognitoJWKSError("Cognito JWKS request failed.") from None

        if response.status_code != 200:
            raise CognitoJWKSError(f"Cognito JWKS request failed with HTTP {response.status_code}.")

        try:
            payload = response.json()
        except ValueError:
            raise CognitoJWKSError("Cognito JWKS response contained invalid JSON.") from None

        self._keys = _parse_rsa_signing_jwks(payload)
        self._last_refresh_at = now
        self._expires_at = now + self._ttl_seconds

    async def get_signing_key(self, kid: str) -> PyJWK:
        """Return the cached or freshly fetched RS256 signing key for `kid`."""
        if not isinstance(kid, str) or not kid.strip():
            raise CognitoJWKSError("JWT header kid must be a non-empty string.")

        now = self._clock()
        if self._keys and now < self._expires_at and kid in self._keys:
            return self._keys[kid]

        async with self._lock:
            now = self._clock()
            cache_valid = bool(self._keys) and now < self._expires_at
            if cache_valid and kid in self._keys:
                return self._keys[kid]

            if not cache_valid:
                await self._refresh(now)
                if kid in self._keys:
                    return self._keys[kid]
                raise CognitoJWKSError("Signing key not found in Cognito JWKS.")

            # Cache is valid but `kid` is unknown: allow at most one refresh per cooldown window.
            if self._last_refresh_at is None or (now - self._last_refresh_at) >= self._unknown_kid_cooldown:
                await self._refresh(now)
                if kid in self._keys:
                    return self._keys[kid]

            raise CognitoJWKSError("Signing key not found in Cognito JWKS.")


async def verify_id_token(
    token: str,
    *,
    settings: Settings,
    expected_nonce: str,
    jwks_client: CognitoJWKSClient,
    leeway_seconds: int = DEFAULT_JWT_LEEWAY_SECONDS,
    now_epoch: Callable[[], float] = time.time,
) -> VerifiedIDTokenClaims:
    """Verify a Cognito OIDC ID token's header, RS256 signature, and required claims."""
    region, user_pool_id, client_id, _domain, _redirect_uri = _require_cognito_endpoints(settings)
    if not isinstance(token, str) or not token.strip():
        raise CognitoTokenVerificationError("ID token must be a non-empty string.")
    if not isinstance(expected_nonce, str) or not expected_nonce.strip():
        raise CognitoTokenVerificationError("Expected nonce must be a non-empty string.")

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as error:
        if "crit" in str(error).lower():
            raise CognitoTokenVerificationError("Unsupported critical (crit) JWT header.") from None
        raise CognitoTokenVerificationError("Malformed JWT header.") from None

    if "crit" in header:
        raise CognitoTokenVerificationError("Unsupported critical (crit) JWT header.")

    if header.get("alg") != "RS256":
        raise CognitoTokenVerificationError("Unsupported JWT algorithm; RS256 is required.")

    kid = header.get("kid")
    if not isinstance(kid, str) or not kid.strip():
        raise CognitoTokenVerificationError("JWT header is missing a valid kid.")

    try:
        signing_key = await jwks_client.get_signing_key(kid)
    except CognitoJWKSError as error:
        raise CognitoTokenVerificationError(str(error)) from error

    expected_issuer = cognito_issuer_url(region, user_pool_id)
    try:
        claims = jwt.decode(
            token,
            key=signing_key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=expected_issuer,
            leeway=leeway_seconds,
            options={
                "require": ["exp", "iat", "iss", "aud", "sub"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_iat": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
    except jwt.PyJWTError:
        raise CognitoTokenVerificationError("Cognito ID token verification failed.") from None

    if claims.get("token_use") != "id":
        raise CognitoTokenVerificationError("Invalid Cognito token_use; expected 'id'.")

    iat = claims.get("iat")
    exp = claims.get("exp")
    if isinstance(iat, bool) or not isinstance(iat, (int, float)):
        raise CognitoTokenVerificationError("Invalid iat claim.")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise CognitoTokenVerificationError("Invalid exp claim.")
    if iat > now_epoch() + leeway_seconds:
        raise CognitoTokenVerificationError("ID token iat claim is in the future.")

    sub = claims.get("sub")
    if (
        not isinstance(sub, str)
        or not sub
        or sub != sub.strip()
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in sub)
    ):
        raise CognitoTokenVerificationError("ID token subject (sub) is missing or malformed.")

    token_nonce = claims.get("nonce")
    if not isinstance(token_nonce, str) or not token_nonce or not hmac.compare_digest(token_nonce, expected_nonce):
        raise CognitoTokenVerificationError("ID token nonce mismatch.")

    aud = claims.get("aud")
    if isinstance(aud, str):
        if aud != client_id:
            raise CognitoTokenVerificationError("ID token audience mismatch.")
        resolved_aud = aud
        has_multiple_audiences = False
    elif isinstance(aud, list):
        if not aud or not all(isinstance(item, str) and item for item in aud) or client_id not in aud:
            raise CognitoTokenVerificationError("ID token audience mismatch.")
        resolved_aud = client_id
        has_multiple_audiences = len(aud) > 1
    else:
        raise CognitoTokenVerificationError("ID token audience is malformed.")

    if "azp" in claims:
        azp = claims["azp"]
        if not isinstance(azp, str) or azp != client_id:
            raise CognitoTokenVerificationError("ID token authorized party (azp) mismatch.")
    elif has_multiple_audiences:
        raise CognitoTokenVerificationError("ID token with multiple audiences requires a matching azp claim.")

    email = claims.get("email") if isinstance(claims.get("email"), str) else None
    name = claims.get("name") if isinstance(claims.get("name"), str) else None
    cognito_username = (
        claims.get("cognito:username") if isinstance(claims.get("cognito:username"), str) else None
    )

    return VerifiedIDTokenClaims(
        sub=sub,
        iss=expected_issuer,
        aud=resolved_aud,
        exp=int(exp),
        iat=int(iat),
        nonce=token_nonce,
        email=email,
        name=name,
        cognito_username=cognito_username,
    )

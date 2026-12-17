"""Amazon Cognito Hosted UI OAuth 2.0 + PKCE (S256) authentication endpoints."""

from __future__ import annotations

import logging
from typing import Annotated
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from agrivibe.auth.cognito import (
    CognitoAuthError,
    CognitoJWKSClient,
    CognitoTokenExchangeError,
    build_authorize_url,
    exchange_authorization_code,
    verify_id_token,
)
from agrivibe.auth.pkce import (
    compute_s256_challenge,
    generate_code_verifier,
    generate_nonce,
    generate_opaque_token,
    generate_state,
)
from agrivibe.auth.store import AuthSession, AuthStoreError, PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.dependencies import get_auth_store, get_current_session, get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthMeResponse(BaseModel):
    """Minimal authenticated farmer profile derived from a verified server-side session."""

    authenticated: bool = True
    user_id: str
    email: str | None = None
    session_id: str
    expires_at: str


class AuthLogoutResponse(BaseModel):
    """Idempotent logout response."""

    authenticated: bool = False


def tx_cookie_name(settings: Settings) -> str:
    """Derive the OAuth transaction-binding cookie name from the configured session cookie name."""
    return f"{settings.auth_cookie_name}_tx"


def _require_auth_enabled(settings: Settings) -> None:
    if not settings.auth_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not enabled.",
        )


def _get_auth_http_client(request: Request) -> httpx.AsyncClient:
    client = getattr(request.app.state, "auth_http_client", None)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is unavailable.",
        )
    return client


def _get_jwks_client(request: Request) -> CognitoJWKSClient:
    jwks_client = getattr(request.app.state, "jwks_client", None)
    if jwks_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is unavailable.",
        )
    return jwks_client


def _set_tx_cookie(response: Response, settings: Settings, token: str) -> None:
    response.set_cookie(
        key=tx_cookie_name(settings),
        value=token,
        max_age=settings.auth_transaction_ttl,
        path="/",
        secure=settings.auth_cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _clear_tx_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=tx_cookie_name(settings),
        path="/",
        secure=settings.auth_cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _set_session_cookie(response: Response, settings: Settings, raw_token: str) -> None:
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=raw_token,
        max_age=settings.auth_session_max_age,
        path="/",
        secure=settings.auth_cookie_secure,
        httponly=True,
        samesite=settings.auth_cookie_same_site,
    )


def _clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.auth_cookie_name,
        path="/",
        secure=settings.auth_cookie_secure,
        httponly=True,
        samesite=settings.auth_cookie_same_site,
    )


def _callback_error(status_code: int, detail: str, settings: Settings) -> JSONResponse:
    response = JSONResponse(
        status_code=status_code,
        content={"detail": detail},
        headers={"Cache-Control": "no-store"},
    )
    _clear_tx_cookie(response, settings)
    return response


def _origin_tuple(raw_url: str) -> tuple[str, str] | None:
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if scheme not in ("http", "https") or not netloc:
        return None
    return scheme, netloc


def _validate_trusted_origin(request: Request, settings: Settings) -> None:
    """Validate Origin or Referer against configured trusted origins for CSRF protection."""
    trusted = {
        origin
        for url in (settings.auth_public_origin, settings.auth_frontend_url)
        if (origin := _origin_tuple(url)) is not None
    }
    raw_header = request.headers.get("origin") or request.headers.get("referer")
    if not raw_header:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid request origin.",
        )
    candidate = _origin_tuple(raw_header)
    if candidate is None or candidate not in trusted:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid request origin.",
        )


@router.get("/login")
async def auth_login(
    settings: Annotated[Settings, Depends(get_settings)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
) -> RedirectResponse:
    """Initiate Cognito Hosted UI OAuth 2.0 Authorization Code + PKCE (S256) login."""
    _require_auth_enabled(settings)

    state = generate_state()
    nonce = generate_nonce()
    code_verifier = generate_code_verifier()
    code_challenge = compute_s256_challenge(code_verifier)
    tx_token = generate_opaque_token()

    try:
        await auth_store.create_transaction(
            state=state,
            tx_cookie_token=tx_token,
            code_verifier=code_verifier,
            nonce=nonce,
            ttl_seconds=settings.auth_transaction_ttl,
        )
    except AuthStoreError:
        logger.warning("OAuth transaction persistence failed during login.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is unavailable.",
        ) from None

    try:
        authorize_url = build_authorize_url(
            settings,
            state=state,
            nonce=nonce,
            code_challenge=code_challenge,
        )
    except (CognitoAuthError, ValueError):
        logger.warning("Failed to build Cognito authorization URL.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is unavailable.",
        ) from None

    response = RedirectResponse(
        url=authorize_url,
        status_code=status.HTTP_302_FOUND,
        headers={"Cache-Control": "no-store"},
    )
    _set_tx_cookie(response, settings, tx_token)
    return response


@router.get("/callback")
async def auth_callback(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
    http_client: Annotated[httpx.AsyncClient, Depends(_get_auth_http_client)],
    jwks_client: Annotated[CognitoJWKSClient, Depends(_get_jwks_client)],
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """Handle Cognito Hosted UI callback, verify OIDC ID token, and issue a session cookie."""
    _require_auth_enabled(settings)

    tx_token = request.cookies.get(tx_cookie_name(settings))
    if not state or not state.strip() or not tx_token or not tx_token.strip():
        return _callback_error(
            status.HTTP_400_BAD_REQUEST,
            "Invalid or expired authentication transaction.",
            settings,
        )

    try:
        tx = await auth_store.consume_transaction(state=state, tx_cookie_token=tx_token)
    except ValueError:
        return _callback_error(
            status.HTTP_400_BAD_REQUEST,
            "Invalid or expired authentication transaction.",
            settings,
        )
    except AuthStoreError:
        logger.warning("OAuth transaction consumption failed during callback.")
        return _callback_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Authentication service is unavailable.",
            settings,
        )

    if tx is None:
        return _callback_error(
            status.HTTP_400_BAD_REQUEST,
            "Invalid or expired authentication transaction.",
            settings,
        )

    if error:
        logger.warning("Cognito returned an authorization error on callback.")
        return _callback_error(
            status.HTTP_400_BAD_REQUEST,
            "Authentication failed.",
            settings,
        )

    if not code or not code.strip():
        return _callback_error(
            status.HTTP_400_BAD_REQUEST,
            "Missing authorization code.",
            settings,
        )

    try:
        tokens = await exchange_authorization_code(
            settings,
            code=code,
            code_verifier=tx.code_verifier,
            http_client=http_client,
        )
    except CognitoTokenExchangeError:
        logger.warning("Cognito authorization code exchange failed.")
        return _callback_error(
            status.HTTP_401_UNAUTHORIZED,
            "Authentication failed.",
            settings,
        )

    try:
        claims = await verify_id_token(
            tokens.id_token,
            settings=settings,
            expected_nonce=tx.nonce,
            jwks_client=jwks_client,
        )
    except CognitoAuthError:
        logger.warning("Cognito ID token verification failed.")
        return _callback_error(
            status.HTTP_401_UNAUTHORIZED,
            "Authentication failed.",
            settings,
        )

    try:
        created = await auth_store.create_session(
            user_id=claims.sub,
            email=claims.email,
            max_age_seconds=settings.auth_session_max_age,
        )
    except AuthStoreError:
        logger.warning("Failed to persist authenticated session after callback.")
        return _callback_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Authentication service is unavailable.",
            settings,
        )

    response = RedirectResponse(
        url=settings.auth_frontend_url,
        status_code=status.HTTP_302_FOUND,
        headers={"Cache-Control": "no-store"},
    )
    _set_session_cookie(response, settings, created.raw_token)
    _clear_tx_cookie(response, settings)
    return response


@router.get("/me", response_model=AuthMeResponse)
async def auth_me(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    session: Annotated[AuthSession, Depends(get_current_session)],
) -> AuthMeResponse:
    """Return minimal authenticated farmer identity from the verified server-side session."""
    _require_auth_enabled(settings)
    response.headers["Cache-Control"] = "no-store"
    return AuthMeResponse(
        authenticated=True,
        user_id=session.user_id,
        email=session.email,
        session_id=str(session.session_id),
        expires_at=session.expires_at.isoformat(),
    )


@router.post("/logout", response_model=None)
async def auth_logout(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    auth_store: Annotated[PostgresAuthStore, Depends(get_auth_store)],
) -> Response:
    """Idempotently revoke the active session and expire the browser session cookie."""
    _require_auth_enabled(settings)
    _validate_trusted_origin(request, settings)

    raw_token = request.cookies.get(settings.auth_cookie_name)
    if raw_token and raw_token.strip():
        try:
            await auth_store.revoke_session(raw_token)
        except ValueError:
            pass
        except AuthStoreError:
            logger.warning("Failed to revoke authentication session during logout.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service is unavailable.",
            ) from None

    accept = (request.headers.get("accept") or "").lower()
    if "text/html" in accept:
        out: Response = RedirectResponse(
            url=settings.auth_frontend_url,
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Cache-Control": "no-store"},
        )
    else:
        out = JSONResponse(
            status_code=status.HTTP_200_OK,
            content=AuthLogoutResponse(authenticated=False).model_dump(),
            headers={"Cache-Control": "no-store"},
        )
    _clear_session_cookie(out, settings)
    return out

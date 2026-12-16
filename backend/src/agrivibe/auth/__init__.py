"""Amazon Cognito OAuth 2.0 / OIDC authentication primitives for AgriVibe.

Phase 3.3b.2b-1 provides pure cryptographic PKCE helpers, Cognito authorization URL
construction, authorization-code exchange (supporting both public PKCE clients and
confidential clients with a client secret), and asynchronous JWKS/ID-token verification.
"""

from agrivibe.auth.cognito import (
    CognitoAuthError,
    CognitoJWKSError,
    CognitoJWKSClient,
    CognitoTokenExchangeError,
    CognitoTokenVerificationError,
    TokenExchangeResult,
    VerifiedIDTokenClaims,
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
    hash_token,
)

__all__ = [
    "CognitoAuthError",
    "CognitoJWKSError",
    "CognitoJWKSClient",
    "CognitoTokenExchangeError",
    "CognitoTokenVerificationError",
    "TokenExchangeResult",
    "VerifiedIDTokenClaims",
    "build_authorize_url",
    "compute_s256_challenge",
    "exchange_authorization_code",
    "generate_code_verifier",
    "generate_nonce",
    "generate_opaque_token",
    "generate_state",
    "hash_token",
    "verify_id_token",
]

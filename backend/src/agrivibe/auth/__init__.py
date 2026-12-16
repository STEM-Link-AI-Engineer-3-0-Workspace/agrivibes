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
from agrivibe.auth.crypto import (
    AuthCryptoError,
    AuthSecretCipher,
    DecryptionError,
    EncryptedValue,
    InvalidEncryptionKeyError,
    UnknownKeyIdError,
    decode_encryption_key,
    parse_previous_keys_json,
    validate_key_id,
)
from agrivibe.auth.pkce import (
    compute_s256_challenge,
    generate_code_verifier,
    generate_nonce,
    generate_opaque_token,
    generate_state,
    hash_token,
)
from agrivibe.auth.store import (
    AuthCleanupResult,
    AuthSession,
    AuthStoreError,
    ConsumedOAuthTransaction,
    CreatedAuthSession,
    OAuthTransactionRecord,
    PostgresAuthStore,
    transaction_aad,
)

__all__ = [
    "AuthCleanupResult",
    "AuthCryptoError",
    "AuthSecretCipher",
    "AuthSession",
    "AuthStoreError",
    "CognitoAuthError",
    "CognitoJWKSError",
    "CognitoJWKSClient",
    "CognitoTokenExchangeError",
    "CognitoTokenVerificationError",
    "ConsumedOAuthTransaction",
    "CreatedAuthSession",
    "DecryptionError",
    "EncryptedValue",
    "InvalidEncryptionKeyError",
    "OAuthTransactionRecord",
    "PostgresAuthStore",
    "TokenExchangeResult",
    "UnknownKeyIdError",
    "VerifiedIDTokenClaims",
    "build_authorize_url",
    "compute_s256_challenge",
    "decode_encryption_key",
    "exchange_authorization_code",
    "generate_code_verifier",
    "generate_nonce",
    "generate_opaque_token",
    "generate_state",
    "hash_token",
    "parse_previous_keys_json",
    "transaction_aad",
    "validate_key_id",
    "verify_id_token",
]

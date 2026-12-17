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
    ChatThreadRecord,
    ConsumedOAuthTransaction,
    CreatedAuthSession,
    DeletingThreadCandidate,
    OAuthTransactionRecord,
    PostgresAuthStore,
    ThreadDeletingError,
    derive_thread_title,
    transaction_aad,
)

__all__ = [
    "AuthCleanupResult",
    "AuthCryptoError",
    "AuthSecretCipher",
    "AuthSession",
    "AuthStoreError",
    "ChatThreadRecord",
    "CognitoAuthError",
    "CognitoJWKSError",
    "CognitoJWKSClient",
    "CognitoTokenExchangeError",
    "CognitoTokenVerificationError",
    "ConsumedOAuthTransaction",
    "CreatedAuthSession",
    "DecryptionError",
    "DeletingThreadCandidate",
    "EncryptedValue",
    "InvalidEncryptionKeyError",
    "OAuthTransactionRecord",
    "PostgresAuthStore",
    "ThreadDeletingError",
    "TokenExchangeResult",
    "UnknownKeyIdError",
    "VerifiedIDTokenClaims",
    "build_authorize_url",
    "compute_s256_challenge",
    "decode_encryption_key",
    "derive_thread_title",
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

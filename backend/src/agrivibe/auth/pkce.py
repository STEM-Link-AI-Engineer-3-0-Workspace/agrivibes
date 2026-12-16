"""Cryptographic PKCE (RFC 7636) and OAuth/OIDC token helpers.

All randomness uses Python's CSPRNG (`secrets`). Functions never log generated
secrets or echo secret values in raised exceptions.
"""

import base64
import hashlib
import re
import secrets

# RFC 7636 Section 4.1: 43 to 128 characters from ALPHA / DIGIT / "-" / "." / "_" / "~".
_CODE_VERIFIER_PATTERN = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$", re.ASCII)


def validate_code_verifier(verifier: str) -> str:
    """Validate that `verifier` conforms to RFC 7636 Section 4.1."""
    if not isinstance(verifier, str) or not _CODE_VERIFIER_PATTERN.fullmatch(verifier):
        raise ValueError(
            "Invalid PKCE code_verifier: must be 43-128 RFC 7636 unreserved characters."
        )
    return verifier


def generate_code_verifier() -> str:
    """Generate a cryptographically random RFC 7636 PKCE code verifier (86 URL-safe characters)."""
    return secrets.token_urlsafe(64)


def compute_s256_challenge(verifier: str) -> str:
    """Compute the RFC 7636 S256 code_challenge: BASE64URL-ENCODE(SHA256(ASCII(verifier))) without padding."""
    validated = validate_code_verifier(verifier)
    digest = hashlib.sha256(validated.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def generate_state() -> str:
    """Generate a 256-bit cryptographically random OAuth `state` parameter."""
    return secrets.token_urlsafe(32)


def generate_nonce() -> str:
    """Generate a 256-bit cryptographically random OIDC `nonce` parameter."""
    return secrets.token_urlsafe(32)


def generate_opaque_token() -> str:
    """Generate a 256-bit cryptographically random opaque token for cookies or sessions."""
    return secrets.token_urlsafe(32)


def hash_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of a non-empty token string."""
    if not isinstance(raw_token, str) or not raw_token:
        raise ValueError("Token to hash must be a non-empty string.")
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

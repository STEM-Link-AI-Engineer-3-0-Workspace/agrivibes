"""Authenticated AES-256-GCM encryption for retrievable authentication secrets at rest.

Used by the upcoming PostgreSQL authentication persistence layer to encrypt
OAuth PKCE code verifiers and OIDC nonces with caller-supplied Associated
Authenticated Data (AAD) and key-ID-based rotation support.

Security invariants:
- AES-256-GCM with strictly 32-byte keys and fresh 12-byte CSPRNG nonces per call.
- Versioned ciphertext format: ``v1:<base64url(nonce || ciphertext_and_tag)>``.
- Caller-supplied non-empty AAD is mandatory for both encryption and decryption.
- Never logs or echoes plaintext, key material, or raw ciphertext in exceptions.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

if TYPE_CHECKING:
    from agrivibe.config import Settings

KEY_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
CIPHERTEXT_VERSION = "v1"

_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", re.ASCII)
_BASE64URL_PATTERN = re.compile(r"^[A-Za-z0-9\-_]+={0,2}$", re.ASCII)


class AuthCryptoError(Exception):
    """Base error for authentication secret encryption/decryption (never includes key/secret material)."""


class InvalidEncryptionKeyError(AuthCryptoError):
    """Raised when an encryption key ID, encoding, or key length is invalid."""


class UnknownKeyIdError(AuthCryptoError):
    """Raised when decryption references an unknown or unconfigured key ID."""


class DecryptionError(AuthCryptoError):
    """Raised when ciphertext is malformed, unversioned, tampered, or AAD does not match."""


def validate_key_id(key_id: str) -> str:
    """Validate an encryption key identifier."""
    if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
        raise InvalidEncryptionKeyError(
            "Encryption key ID must be 1-64 ASCII characters starting with an alphanumeric character."
        )
    return key_id


def _strict_b64url_decode(raw_b64: str, *, error_cls: type[AuthCryptoError], label: str) -> bytes:
    """Decode strict URL-safe Base64 (padded or unpadded) and reject malformed encodings."""
    if not isinstance(raw_b64, str) or not raw_b64 or not _BASE64URL_PATTERN.fullmatch(raw_b64):
        raise error_cls(f"Invalid URL-safe Base64 encoding for {label}.")
    if len(raw_b64) % 4 == 1:
        raise error_cls(f"Invalid URL-safe Base64 length for {label}.")
    if "=" in raw_b64 and len(raw_b64) % 4 != 0:
        raise error_cls(f"Invalid URL-safe Base64 padding for {label}.")

    padded = raw_b64 + ("=" * ((4 - len(raw_b64) % 4) % 4))
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except ValueError:
        raise error_cls(f"Invalid URL-safe Base64 encoding for {label}.") from None

    # Canonical re-encode check rejects excessive/insufficient/misplaced padding and non-zero pad bits.
    canonical_padded = base64.urlsafe_b64encode(decoded).decode("ascii")
    canonical_unpadded = canonical_padded.rstrip("=")
    if "=" in raw_b64:
        if raw_b64 != canonical_padded:
            raise error_cls(f"Invalid URL-safe Base64 padding for {label}.")
    elif raw_b64 != canonical_unpadded:
        raise error_cls(f"Non-canonical URL-safe Base64 encoding for {label}.")

    return decoded


def decode_encryption_key(raw_b64: str) -> bytes:
    """Decode a URL-safe Base64 AES-256 key and enforce an exact 32-byte decoded length."""
    decoded = _strict_b64url_decode(raw_b64, error_cls=InvalidEncryptionKeyError, label="encryption key")
    if len(decoded) != KEY_BYTES:
        raise InvalidEncryptionKeyError(f"Encryption key must decode to exactly {KEY_BYTES} bytes.")
    return decoded


def parse_previous_keys_json(raw_json: str) -> dict[str, bytes]:
    """Parse a JSON mapping of previous key IDs to URL-safe Base64 32-byte keys.

    Rejects malformed JSON, non-object payloads, duplicate key IDs, invalid key IDs,
    invalid Base64 encodings, and wrong decoded key lengths without exposing key values.
    """
    if not isinstance(raw_json, str) or not raw_json.strip():
        raise InvalidEncryptionKeyError("AUTH_ENCRYPTION_PREVIOUS_KEYS must be a valid JSON object.")

    def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for k, v in pairs:
            if k in result:
                raise InvalidEncryptionKeyError("Duplicate key ID found in AUTH_ENCRYPTION_PREVIOUS_KEYS.")
            result[k] = v
        return result

    try:
        parsed = json.loads(raw_json, object_pairs_hook=_reject_duplicate_keys)
    except InvalidEncryptionKeyError:
        raise
    except ValueError:
        raise InvalidEncryptionKeyError("AUTH_ENCRYPTION_PREVIOUS_KEYS must be valid JSON.") from None

    if not isinstance(parsed, dict):
        raise InvalidEncryptionKeyError("AUTH_ENCRYPTION_PREVIOUS_KEYS must be a JSON object mapping key IDs to keys.")

    decoded_keys: dict[str, bytes] = {}
    for raw_key_id, raw_key_val in parsed.items():
        key_id = validate_key_id(raw_key_id)
        if not isinstance(raw_key_val, str):
            raise InvalidEncryptionKeyError("Every value in AUTH_ENCRYPTION_PREVIOUS_KEYS must be a Base64 string.")
        decoded_keys[key_id] = decode_encryption_key(raw_key_val)

    return decoded_keys


def _normalize_aad(aad: bytes | str) -> bytes:
    if isinstance(aad, str):
        try:
            aad_bytes = aad.encode("utf-8")
        except UnicodeEncodeError:
            raise AuthCryptoError("AAD must be valid UTF-8.") from None
    elif isinstance(aad, bytes):
        aad_bytes = aad
    else:
        raise AuthCryptoError("AAD must be a non-empty bytes or str value.")
    if not aad_bytes:
        raise AuthCryptoError("AAD must be non-empty.")
    return aad_bytes


@dataclass(frozen=True)
class EncryptedValue:
    """Versioned authenticated ciphertext paired with the key ID used to encrypt it."""

    key_id: str
    ciphertext: str

    def __repr__(self) -> str:
        return f"EncryptedValue(key_id={self.key_id!r}, ciphertext='[REDACTED]')"


class AuthSecretCipher:
    """AES-256-GCM cipher ring supporting one active key for writes and previous keys for rotation."""

    def __init__(
        self,
        *,
        active_key_id: str,
        active_key: bytes,
        previous_keys: Mapping[str, bytes] | None = None,
    ) -> None:
        validated_active_id = validate_key_id(active_key_id)
        if not isinstance(active_key, bytes) or len(active_key) != KEY_BYTES:
            raise InvalidEncryptionKeyError(f"Active encryption key must be exactly {KEY_BYTES} bytes.")

        ciphers: dict[str, AESGCM] = {validated_active_id: AESGCM(active_key)}
        if previous_keys:
            for prev_id, prev_key in previous_keys.items():
                validated_prev_id = validate_key_id(prev_id)
                if validated_prev_id == validated_active_id:
                    raise InvalidEncryptionKeyError(
                        "Active encryption key ID must not conflict with previous key IDs."
                    )
                if not isinstance(prev_key, bytes) or len(prev_key) != KEY_BYTES:
                    raise InvalidEncryptionKeyError(f"Previous encryption key must be exactly {KEY_BYTES} bytes.")
                ciphers[validated_prev_id] = AESGCM(prev_key)

        self._active_key_id = validated_active_id
        self._ciphers = ciphers

    def __repr__(self) -> str:
        return (
            f"AuthSecretCipher(active_key_id={self._active_key_id!r}, "
            f"configured_key_ids={sorted(self._ciphers)!r})"
        )

    @property
    def active_key_id(self) -> str:
        return self._active_key_id

    @classmethod
    def from_settings(cls, settings: Settings) -> AuthSecretCipher:
        """Construct an AuthSecretCipher from validated application Settings."""
        if not settings.auth_encryption_key_id or settings.auth_encryption_key is None:
            raise InvalidEncryptionKeyError("AUTH_ENCRYPTION_KEY_ID and AUTH_ENCRYPTION_KEY must be configured.")
        active_key = decode_encryption_key(settings.auth_encryption_key.get_secret_value())
        previous_keys = (
            parse_previous_keys_json(settings.auth_encryption_previous_keys.get_secret_value())
            if settings.auth_encryption_previous_keys is not None
            else None
        )
        return cls(
            active_key_id=settings.auth_encryption_key_id,
            active_key=active_key,
            previous_keys=previous_keys,
        )

    def encrypt(self, plaintext: str, *, aad: bytes | str) -> EncryptedValue:
        """Encrypt a non-empty plaintext string with the active AES-256-GCM key and mandatory AAD."""
        if not isinstance(plaintext, str) or not plaintext:
            raise AuthCryptoError("Plaintext to encrypt must be a non-empty string.")
        try:
            plaintext_bytes = plaintext.encode("utf-8")
        except UnicodeEncodeError:
            raise AuthCryptoError("Plaintext must be valid UTF-8.") from None
        aad_bytes = _normalize_aad(aad)
        nonce = secrets.token_bytes(NONCE_BYTES)
        ct_and_tag = self._ciphers[self._active_key_id].encrypt(nonce, plaintext_bytes, aad_bytes)
        encoded = base64.urlsafe_b64encode(nonce + ct_and_tag).rstrip(b"=").decode("ascii")
        return EncryptedValue(key_id=self._active_key_id, ciphertext=f"{CIPHERTEXT_VERSION}:{encoded}")

    def decrypt(self, ciphertext: str, *, key_id: str, aad: bytes | str) -> str:
        """Decrypt a versioned ciphertext using `key_id` and mandatory AAD."""
        validated_key_id = validate_key_id(key_id)
        cipher = self._ciphers.get(validated_key_id)
        if cipher is None:
            raise UnknownKeyIdError("Unknown encryption key ID.")

        if not isinstance(ciphertext, str) or ":" not in ciphertext:
            raise DecryptionError("Ciphertext is missing a valid version prefix.")
        version, payload_b64 = ciphertext.split(":", 1)
        if version != CIPHERTEXT_VERSION or not payload_b64:
            raise DecryptionError("Unsupported or malformed ciphertext version.")

        aad_bytes = _normalize_aad(aad)
        raw = _strict_b64url_decode(payload_b64, error_cls=DecryptionError, label="ciphertext")
        if len(raw) < NONCE_BYTES + TAG_BYTES + 1:
            raise DecryptionError("Ciphertext payload is truncated or malformed.")

        nonce = raw[:NONCE_BYTES]
        ct_and_tag = raw[NONCE_BYTES:]
        try:
            plaintext_bytes = cipher.decrypt(nonce, ct_and_tag, aad_bytes)
        except InvalidTag:
            raise DecryptionError("Ciphertext authentication failed.") from None

        try:
            return plaintext_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise DecryptionError("Decrypted payload is not valid UTF-8.") from None

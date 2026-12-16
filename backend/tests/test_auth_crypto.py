"""Offline unit tests for Case 4 Phase 3.3b.2b-2 Step 2A: AES-256-GCM authentication secret encryption."""

import base64

import pytest

from agrivibe.auth.crypto import (
    AuthCryptoError,
    AuthSecretCipher,
    DecryptionError,
    InvalidEncryptionKeyError,
    UnknownKeyIdError,
    decode_encryption_key,
    parse_previous_keys_json,
)
from agrivibe.config import Settings

_KEY_1 = bytes(range(32))
_KEY_0 = bytes(range(32, 64))
_KEY_1_B64 = base64.urlsafe_b64encode(_KEY_1).decode("ascii")
_KEY_0_B64 = base64.urlsafe_b64encode(_KEY_0).decode("ascii")


def test_encrypt_decrypt_round_trip_and_fresh_nonces():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    aad = "tx-123:code_verifier:state-hash-abc"

    enc1 = cipher.encrypt("pkce-verifier-secret-value", aad=aad)
    enc2 = cipher.encrypt("pkce-verifier-secret-value", aad=aad)

    assert enc1.key_id == "k1"
    assert enc2.key_id == "k1"
    assert enc1.ciphertext.startswith("v1:")
    assert enc2.ciphertext.startswith("v1:")
    assert enc1.ciphertext != enc2.ciphertext  # Fresh random 12-byte nonce per encryption.
    assert "pkce-verifier-secret-value" not in repr(enc1)
    assert enc1.ciphertext not in repr(enc1)

    assert cipher.decrypt(enc1.ciphertext, key_id=enc1.key_id, aad=aad) == "pkce-verifier-secret-value"
    assert cipher.decrypt(enc2.ciphertext, key_id=enc2.key_id, aad=aad) == "pkce-verifier-secret-value"


def test_aad_mismatch_and_empty_aad_are_rejected():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    enc = cipher.encrypt("oidc-nonce-value", aad="tx-1:nonce:hash-a")

    with pytest.raises(DecryptionError, match="authentication failed"):
        cipher.decrypt(enc.ciphertext, key_id=enc.key_id, aad="tx-1:nonce:hash-b")

    with pytest.raises(AuthCryptoError, match="non-empty"):
        cipher.encrypt("oidc-nonce-value", aad="")

    with pytest.raises(AuthCryptoError, match="non-empty"):
        cipher.decrypt(enc.ciphertext, key_id=enc.key_id, aad=b"")


def test_ciphertext_tampering_invalid_version_and_malformed_base64_fail():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    aad = "tx-9:code_verifier:hash-9"
    enc = cipher.encrypt("verifier-abc", aad=aad)

    # Tamper one byte inside the decoded payload.
    _ver, payload_b64 = enc.ciphertext.split(":", 1)
    padded = payload_b64 + ("=" * ((4 - len(payload_b64) % 4) % 4))
    raw = bytearray(base64.urlsafe_b64decode(padded))
    raw[-1] ^= 0x01
    tampered = "v1:" + base64.urlsafe_b64encode(bytes(raw)).rstrip(b"=").decode("ascii")

    with pytest.raises(DecryptionError, match="authentication failed"):
        cipher.decrypt(tampered, key_id="k1", aad=aad)

    # Wrong version prefix.
    with pytest.raises(DecryptionError, match="version"):
        cipher.decrypt(f"v2:{payload_b64}", key_id="k1", aad=aad)

    # Unversioned ciphertext.
    with pytest.raises(DecryptionError, match="version"):
        cipher.decrypt(payload_b64, key_id="k1", aad=aad)

    # Malformed Base64.
    with pytest.raises(DecryptionError, match="Base64"):
        cipher.decrypt("v1:not!valid@base64", key_id="k1", aad=aad)

    # Truncated ciphertext.
    short_b64 = base64.urlsafe_b64encode(b"too-short").rstrip(b"=").decode("ascii")
    with pytest.raises(DecryptionError, match="truncated"):
        cipher.decrypt(f"v1:{short_b64}", key_id="k1", aad=aad)


def test_unknown_key_id_and_invalid_key_lengths_fail():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    enc = cipher.encrypt("secret", aad="tx:field:hash")

    with pytest.raises(UnknownKeyIdError, match="Unknown"):
        cipher.decrypt(enc.ciphertext, key_id="k99", aad="tx:field:hash")

    with pytest.raises(InvalidEncryptionKeyError, match="32 bytes"):
        AuthSecretCipher(active_key_id="k1", active_key=b"too-short")

    with pytest.raises(InvalidEncryptionKeyError, match="32 bytes"):
        AuthSecretCipher(active_key_id="k1", active_key=_KEY_1, previous_keys={"k0": b"short"})

    with pytest.raises(InvalidEncryptionKeyError, match="conflict"):
        AuthSecretCipher(active_key_id="k1", active_key=_KEY_1, previous_keys={"k1": _KEY_0})

    short_b64 = base64.urlsafe_b64encode(b"x" * 16).decode("ascii")
    with pytest.raises(InvalidEncryptionKeyError, match="32 bytes"):
        decode_encryption_key(short_b64)


def test_key_rotation_decrypts_previous_key_and_encrypts_with_active_key():
    old_cipher = AuthSecretCipher(active_key_id="k0", active_key=_KEY_0)
    aad = "tx-rot:nonce:hash-rot"
    old_enc = old_cipher.encrypt("in-flight-nonce", aad=aad)
    assert old_enc.key_id == "k0"

    rotated_cipher = AuthSecretCipher(
        active_key_id="k1",
        active_key=_KEY_1,
        previous_keys={"k0": _KEY_0},
    )
    # Decryption with previous key ID succeeds.
    assert rotated_cipher.decrypt(old_enc.ciphertext, key_id="k0", aad=aad) == "in-flight-nonce"

    # New encryptions always use the active key ID.
    new_enc = rotated_cipher.encrypt("new-nonce", aad=aad)
    assert new_enc.key_id == "k1"
    assert rotated_cipher.decrypt(new_enc.ciphertext, key_id="k1", aad=aad) == "new-nonce"


def test_from_settings_builds_rotated_cipher_without_exposing_keys():
    settings = Settings(
        _env_file=None,
        openai_api_key="test-openai-key",
        pinecone_api_key="test-pinecone-key",
        database_url="postgresql://agrivibe:pw@127.0.0.1:5432/agrivibe",
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_TestPool1",
        cognito_client_id="test-client-id-123",
        cognito_domain="https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
        cognito_redirect_uri="http://localhost:8000/auth/callback",
        auth_encryption_key_id="k1",
        auth_encryption_key=_KEY_1_B64,
        auth_encryption_previous_keys=f'{{"k0": "{_KEY_0_B64}"}}',
    )
    cipher = AuthSecretCipher.from_settings(settings)
    assert cipher.active_key_id == "k1"
    assert _KEY_1_B64 not in repr(cipher)
    assert _KEY_0_B64 not in repr(cipher)

    aad = "tx-settings:verifier:h"
    enc = cipher.encrypt("verifier-123", aad=aad)
    assert cipher.decrypt(enc.ciphertext, key_id="k1", aad=aad) == "verifier-123"


def test_parse_previous_keys_json_rejects_duplicates_and_malformed_input():
    with pytest.raises(InvalidEncryptionKeyError, match="Duplicate key ID"):
        parse_previous_keys_json(f'{{"k0": "{_KEY_0_B64}", "k0": "{_KEY_1_B64}"}}')

    with pytest.raises(InvalidEncryptionKeyError, match="valid JSON"):
        parse_previous_keys_json("{not-json}")

    with pytest.raises(InvalidEncryptionKeyError, match="JSON object"):
        parse_previous_keys_json("[]")


def test_base64url_validation_accepts_padded_and_unpadded_and_rejects_malformed_padding():
    # Valid padded and unpadded 32-byte keys are accepted.
    assert decode_encryption_key(_KEY_1_B64) == _KEY_1
    assert decode_encryption_key(_KEY_1_B64.rstrip("=")) == _KEY_1

    # Excessive padding, insufficient padding, misplaced padding, and standard Base64 chars fail.
    unpadded = _KEY_1_B64.rstrip("=")
    for bad_b64 in (
        unpadded + "==",  # 32 bytes requires exactly 1 '=' when padded, not 2
        unpadded + "===",
        "A" + "=" + unpadded[2:],  # misplaced '='
        _KEY_1_B64[:-2] + "+=",  # non-URL-safe '+'
        _KEY_1_B64[:-2] + "/=",  # non-URL-safe '/'
        base64.urlsafe_b64encode(b"a").decode("ascii")[:-1],  # insufficient padding ('YQ=')
    ):
        with pytest.raises(InvalidEncryptionKeyError):
            decode_encryption_key(bad_b64)


def test_decrypt_validates_key_id_before_lookup():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    enc = cipher.encrypt("secret-val", aad="tx:field:hash")

    for bad_key_id in ("", "   ", "bad key!", "../k1", "-leading-dash"):
        with pytest.raises(InvalidEncryptionKeyError):
            cipher.decrypt(enc.ciphertext, key_id=bad_key_id, aad="tx:field:hash")

    with pytest.raises(UnknownKeyIdError, match="Unknown encryption key ID"):
        cipher.decrypt(enc.ciphertext, key_id="k99", aad="tx:field:hash")


def test_invalid_utf8_surrogates_raise_generic_crypto_error_without_leaking_input():
    cipher = AuthSecretCipher(active_key_id="k1", active_key=_KEY_1)
    bad_plaintext = "secret-prefix-\ud800-suffix"
    bad_aad = "aad-prefix-\ud800-suffix"

    with pytest.raises(AuthCryptoError, match="valid UTF-8") as exc_pt:
        cipher.encrypt(bad_plaintext, aad="valid-aad")
    assert "secret-prefix" not in str(exc_pt.value)

    with pytest.raises(AuthCryptoError, match="valid UTF-8") as exc_aad:
        cipher.encrypt("valid-plaintext", aad=bad_aad)
    assert "aad-prefix" not in str(exc_aad.value)

    enc = cipher.encrypt("valid-plaintext", aad="valid-aad")
    with pytest.raises(AuthCryptoError, match="valid UTF-8") as exc_dec_aad:
        cipher.decrypt(enc.ciphertext, key_id="k1", aad=bad_aad)
    assert "aad-prefix" not in str(exc_dec_aad.value)

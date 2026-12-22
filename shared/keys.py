"""API key generation and SHA-256 hashing helpers; hash_api_key runs on the gateway hot path."""

import hashlib
import secrets

KEY_PREFIX_LENGTH = 8


def create_raw_api_key() -> str:
    """Generate a new Tomato API key formatted as tmt_<random_urlsafe>."""
    return "tmt_" + secrets.token_urlsafe(32)


def get_key_prefix(raw_key: str) -> str:
    """Return the first 8 characters of a key for safe display."""
    return raw_key[:KEY_PREFIX_LENGTH]


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key (never log or store raw keys)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key, key_prefix, key_hash) for provisioning a new team key."""
    raw_key = create_raw_api_key()
    return raw_key, get_key_prefix(raw_key), hash_api_key(raw_key)

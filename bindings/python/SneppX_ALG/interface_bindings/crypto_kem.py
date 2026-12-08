"""Fail-closed ML-KEM facade and X25519 bindings.

No standards-compliant ML-KEM backend is available. The low-level Kyber CPA
prototype is research-only and must not be used as a KEM. X25519 uses the
``cryptography`` backend.
"""

import os
from typing import Optional, Tuple

from .c_loader import load_library

_LIB, _HAS_C = load_library("neural_security_c")


def _require_kyber_backend() -> None:
    """Refuse to fabricate ML-KEM keys/ciphertexts/shared secrets.

    The pure-Python bindings do not expose a FIPS-validated ML-KEM implementation.
    The bundled round-3 Kyber code is experimental and not FIPS interoperable.
    Returning random bytes here used to make both peers derive unrelated
    secrets while reporting success, so callers must get an explicit error.
    """
    raise RuntimeError(
        "ML-KEM is not available through the Python bindings; refusing to "
        "fabricate keys, ciphertexts or shared secrets"
    )


# ---- Experimental round-3 Kyber (ML-KEM lineage) -------------------------


class KyberKEM:
    """Fail-closed ML-KEM facade.

    Parameter identifiers are retained for compatibility, but no
    standards-compliant ML-KEM backend is available. All operations raise
    RuntimeError rather than using the experimental CPA prototype.
    """

    MODE_ML_KEM_512 = 512
    MODE_ML_KEM_768 = 768
    MODE_ML_KEM_1024 = 1024

    def __init__(self, mode: int = MODE_ML_KEM_1024):
        self.mode = mode
        self._has_c = _HAS_C

    def keypair(self, seed: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        _require_kyber_backend()

    def encapsulate(self, pk: bytes) -> Tuple[bytes, bytes]:
        _require_kyber_backend()

    def decapsulate(self, sk: bytes, ct: bytes) -> Optional[bytes]:
        _require_kyber_backend()


# ---- X25519 (ECDH over Curve25519) --------------------------------------


class X25519:
    """X25519 elliptic-curve Diffie-Hellman key exchange."""

    @staticmethod
    def keypair(private: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        try:
            from cryptography.hazmat.primitives.asymmetric.x25519 import (
                X25519PrivateKey,
            )

            if private:
                sk = X25519PrivateKey.from_private_bytes(private)
            else:
                sk = X25519PrivateKey.generate()
            pk = sk.public_key()
            return sk.private_bytes_raw(), pk.public_bytes_raw()
        except ImportError as exc:
            raise RuntimeError(
                "X25519 requires the 'cryptography' backend; refusing to fabricate keys"
            ) from exc

    @staticmethod
    def dh(private: bytes, public: bytes) -> bytes:
        try:
            from cryptography.hazmat.primitives.asymmetric.x25519 import (
                X25519PrivateKey,
                X25519PublicKey,
            )

            sk = X25519PrivateKey.from_private_bytes(private)
            return sk.exchange(X25519PublicKey.from_public_bytes(public))
        except ImportError as exc:
            raise RuntimeError(
                "X25519 requires the 'cryptography' backend; refusing to fabricate shared secrets"
            ) from exc

    @staticmethod
    def scalar_mult(private: bytes, basepoint: bytes) -> bytes:
        return X25519.dh(private, basepoint)

"""Security and privacy of the sensing service (Tier 4, item 4.5).

Follows the key issues of 3GPP TR 33.777 (Rel-20 study on security and privacy of ISAC) and the threat
analysis of ETSI GR ISC 004, at the level a simulator can show:

* Sensing request authorisation: the AF presents a bearer token, as in an OAuth 2.0 client-credentials
  grant (TR 33.777 solution 1.5 studies OAuth-based authorisation). Tokens are compact JWT-style
  strings signed with HMAC-SHA256 by the operator's authorisation server; the sensing function checks
  signature, issuer, expiry, scope and the area the AF may sense.
* Sensing entity to sensing function link (TR 33.777 key issue 2): every report is sealed with
  AES-256-GCM (confidentiality and integrity, message counter as associated data, replay rejected).
* Privacy: exclusion zones in which no object is ever reported, and a retention limit after which the
  sensing function deletes stored results.

The ``cryptography`` package is needed only for the sealed link (pip install ".[security]"); tokens,
exclusion zones and retention use the standard library and NumPy.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import struct
import time
from dataclasses import dataclass, field

import numpy as np


class AuthError(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# --------------------------------------------------------------------------- request authorisation
@dataclass
class AuthorizationServer:
    """Issues and verifies sensing-service access tokens (HMAC-SHA256, JWT layout)."""

    key: bytes = field(default_factory=lambda: os.urandom(32))
    issuer: str = "operator-as"

    def issue(self, af_id: str, scopes=("sensing:uav",), lifetime_s: float = 3600.0, area: dict | None = None,
              now: float | None = None) -> str:
        now = time.time() if now is None else now
        head = {"alg": "HS256", "typ": "JWT"}
        claims = {"iss": self.issuer, "sub": af_id, "scope": " ".join(scopes), "iat": int(now),
                  "exp": int(now + lifetime_s)}
        if area is not None:
            claims["area"] = area          # {"center": [x, y], "radius_m": r}: where this AF may sense
        msg = _b64(json.dumps(head, separators=(",", ":")).encode()) + "." + \
            _b64(json.dumps(claims, separators=(",", ":")).encode())
        sig = hmac.new(self.key, msg.encode(), hashlib.sha256).digest()
        return msg + "." + _b64(sig)

    def verify(self, token: str, af_id: str, scope: str = "sensing:uav", now: float | None = None) -> dict:
        now = time.time() if now is None else now
        try:
            h, c, s = token.split(".")
        except (ValueError, AttributeError):
            raise AuthError("malformed token")
        sig = hmac.new(self.key, f"{h}.{c}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(sig, _unb64(s)):
            raise AuthError("bad signature")
        claims = json.loads(_unb64(c))
        if claims.get("iss") != self.issuer:
            raise AuthError("wrong issuer")
        if claims.get("sub") != af_id:
            raise AuthError("token issued to another AF")
        if now >= claims.get("exp", 0):
            raise AuthError("token expired")
        if scope not in claims.get("scope", "").split():
            raise AuthError(f"scope {scope} not granted")
        return claims


def area_allowed(claims: dict, center, radius_m: float) -> bool:
    """The requested circle must lie inside the area the token grants (no area claim: anywhere)."""
    a = claims.get("area")
    if a is None:
        return True
    d = float(np.linalg.norm(np.asarray(center, float)[:2] - np.asarray(a["center"], float)[:2]))
    return d + radius_m <= a["radius_m"] + 1e-9


# --------------------------------------------------------------------------- sealed SenE -> SenF link
class SealedLink:
    """AES-256-GCM sealing of sensing reports between one sensing entity and the sensing function.

    Wire format: 8-byte counter | 12-byte nonce | ciphertext+tag. The counter is authenticated as
    associated data and must increase, so a replayed or reordered message is rejected."""

    def __init__(self, key: bytes | None = None, entity: str = ""):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as e:      # optional dependency
            raise ImportError("the sealed link needs the 'cryptography' package: pip install '.[security]'") from e
        self.key = key or AESGCM.generate_key(bit_length=256)
        self._aead = AESGCM(self.key)
        self.entity = entity.encode()
        self._tx = 0
        self._rx = -1

    def seal(self, msg: dict) -> bytes:
        self._tx += 1
        ctr = struct.pack(">Q", self._tx)
        nonce = os.urandom(12)
        body = json.dumps(msg, separators=(",", ":"), default=_jsonable).encode()
        return ctr + nonce + self._aead.encrypt(nonce, body, ctr + self.entity)

    def open(self, blob: bytes) -> dict:
        from cryptography.exceptions import InvalidTag
        ctr, nonce, ct = blob[:8], blob[8:20], blob[20:]
        n = struct.unpack(">Q", ctr)[0]
        if n <= self._rx:
            raise AuthError("replayed or reordered message")
        try:
            body = self._aead.decrypt(nonce, ct, ctr + self.entity)
        except InvalidTag:
            raise AuthError("message failed integrity check")
        self._rx = n
        return json.loads(body)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


# --------------------------------------------------------------------------- privacy
@dataclass
class ExclusionZone:
    """No object inside this cylinder is ever reported (a hospital, a private garden, a prison yard)."""

    center: tuple
    radius_m: float
    z_min_m: float = -1e9
    z_max_m: float = 1e9
    name: str = ""

    def contains(self, p) -> bool:
        p = np.asarray(p, float)
        return bool(np.linalg.norm(p[:2] - np.asarray(self.center, float)[:2]) <= self.radius_m
                    and self.z_min_m <= p[2] <= self.z_max_m)


def apply_exclusion(objects: list[dict], zones: list[ExclusionZone]) -> list[dict]:
    return [o for o in objects if not any(z.contains(o["position_m"]) for z in zones)]


@dataclass
class ResultStore:
    """Sensing results kept by the sensing function, deleted after ``retention_s``."""

    retention_s: float = 300.0
    _items: list = field(default_factory=list)

    def add(self, result: dict, t: float):
        self._items.append((t, result))
        self.purge(t)

    def purge(self, now: float):
        self._items = [(t, r) for t, r in self._items if now - t <= self.retention_s]

    def __len__(self):
        return len(self._items)

    def oldest(self) -> float | None:
        return self._items[0][0] if self._items else None

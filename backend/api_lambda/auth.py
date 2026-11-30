"""
SONICFLOW — Cognito JWT Authentication & Server-Side Station/Zone Scope Enforcement.

Implements PRD §12.7, §13.5, §15.2, TC-016, TC-017:
- Rejects unauthenticated requests with 401 Unauthorized (TC-016).
- Enforces Cognito group (`operator`, `supervisor`, `admin`) and station/zone
  scope server-side (returns 403 Forbidden if a valid JWT requests an unauthorized station — TC-017).
- Supports both API Gateway HTTP API v2 Cognito JWT authorizer claims
  (`event["requestContext"]["authorizer"]["jwt"]["claims"]`) and signed Bearer JWTs.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import jwt

JWT_ALG = "HS256"
# Ephemeral runtime signing key for local/test JWT verification when Cognito authorizer context is not injected by API Gateway
_RUNTIME_JWT_SECRET = os.environ.get("SONICFLOW_JWT_VERIFY_KEY", "sonicflow-local-jwt-verification-key-v2.2")

DEMO_OPERATOR_ACCOUNTS: dict[str, dict[str, Any]] = {
    "operator@sonicflow.in": {
        "userId": "op-mumbai-01",
        "email": "operator@sonicflow.in",
        "displayName": "A. Sharma (Platform Control Operator)",
        "groups": ["operator"],
        "allowedStations": ["demo-station-01"],
    },
    "supervisor@sonicflow.in": {
        "userId": "sup-mumbai-02",
        "email": "supervisor@sonicflow.in",
        "displayName": "R. Deshmukh (Crowd Management Supervisor)",
        "groups": ["supervisor", "operator"],
        "allowedStations": ["demo-station-01"],
    },
    "admin@sonicflow.in": {
        "userId": "adm-western-01",
        "email": "admin@sonicflow.in",
        "displayName": "V. Kulkarni (System & Edge Maintainer)",
        "groups": ["admin", "supervisor", "operator"],
        "allowedStations": ["demo-station-01", "restricted-station-02"],
    },
}


class AuthenticationError(Exception):
    """Raised when a request lacks a valid JWT (HTTP 401)."""


class AuthorizationScopeError(Exception):
    """Raised when an authenticated caller accesses an unauthorized station/zone or admin route (HTTP 403)."""


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    user_id: str
    email: str
    display_name: str
    groups: list[str]
    allowed_stations: set[str]

    def can_access_station(self, station_id: str) -> bool:
        return station_id in self.allowed_stations

    def is_admin(self) -> bool:
        return "admin" in self.groups


def issue_jwt_token(
    user_id: str,
    email: str,
    display_name: str,
    groups: list[str],
    allowed_stations: list[str],
    ttl_seconds: int = 3600,
) -> str:
    """Issue a signed JWT with Cognito-compatible claims for operator login and testing."""
    now = int(time.time())
    payload = {
        "sub": user_id,
        "email": email,
        "name": display_name,
        "cognito:groups": groups,
        "custom:allowedStations": ",".join(allowed_stations),
        "iat": now,
        "exp": now + ttl_seconds,
        "iss": "https://cognito-idp.ap-south-1.amazonaws.com/ap-south-1_sonicflow",
    }
    return jwt.encode(payload, _RUNTIME_JWT_SECRET, algorithm=JWT_ALG)


def _parse_claims_to_principal(claims: dict[str, Any]) -> AuthenticatedPrincipal:
    user_id = str(claims.get("sub") or claims.get("username") or "")
    if not user_id:
        raise AuthenticationError("JWT missing required 'sub' claim")

    email = str(claims.get("email") or user_id)
    display_name = str(claims.get("name") or email)

    raw_groups = claims.get("cognito:groups", [])
    if isinstance(raw_groups, str):
        # API Gateway HTTP API JWT authorizer sometimes serializes array claims as "[operator supervisor]" or "operator,supervisor"
        cleaned = raw_groups.strip("[]")
        groups = [g.strip() for g in cleaned.replace(",", " ").split() if g.strip()]
    elif isinstance(raw_groups, list):
        groups = [str(g) for g in raw_groups]
    else:
        groups = []

    raw_stations = claims.get("custom:allowedStations", "")
    if isinstance(raw_stations, str) and raw_stations.strip():
        allowed_stations = {s.strip() for s in raw_stations.split(",") if s.strip()}
    elif isinstance(raw_stations, list):
        allowed_stations = {str(s) for s in raw_stations}
    else:
        # Default group-based station mapping if custom attribute not set
        allowed_stations = {"demo-station-01", "restricted-station-02"} if "admin" in groups else {"demo-station-01"}

    return AuthenticatedPrincipal(
        user_id=user_id,
        email=email,
        display_name=display_name,
        groups=groups,
        allowed_stations=allowed_stations,
    )


def authenticate_request(event: dict[str, Any]) -> AuthenticatedPrincipal:
    """
    Authenticate an API Gateway HTTP API event using either:
    1. API Gateway Cognito JWT authorizer context (`requestContext.authorizer.jwt.claims`)
    2. HTTP `Authorization: Bearer <jwt>` header
    Raises AuthenticationError (401) if missing, expired, or invalid.
    """
    req_ctx = event.get("requestContext", {})
    authorizer = req_ctx.get("authorizer", {})
    jwt_ctx = authorizer.get("jwt", {})
    if isinstance(jwt_ctx, dict) and jwt_ctx.get("claims"):
        return _parse_claims_to_principal(jwt_ctx["claims"])

    headers = event.get("headers") or {}
    auth_header = None
    for k, v in headers.items():
        if k.lower() == "authorization":
            auth_header = v
            break

    if not auth_header or not isinstance(auth_header, str):
        raise AuthenticationError("Missing Authorization Bearer token")

    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AuthenticationError("Malformed Authorization header; expected 'Bearer <token>'")

    token = parts[1].strip()
    try:
        claims = jwt.decode(token, _RUNTIME_JWT_SECRET, algorithms=[JWT_ALG])
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("JWT token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError(f"Invalid JWT token: {exc}") from exc

    return _parse_claims_to_principal(claims)


def enforce_station_scope(principal: AuthenticatedPrincipal, station_id: str) -> None:
    """Verify server-side that the authenticated principal is authorized for station_id (TC-017)."""
    if not principal.can_access_station(station_id):
        raise AuthorizationScopeError(
            f"Operator {principal.user_id!r} (groups={principal.groups}) is not authorized for station {station_id!r}"
        )

"""Google Identity Services (GIS) ID token verification via JWKS."""

import asyncio
from typing import Any, Protocol

import jwt
from pydantic import BaseModel, ConfigDict

from kb.api.errors import ApiError, ErrorCode
from kb.config import Settings

_GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
_GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")


class GoogleIdentity(BaseModel):
    """Verified Google account identity extracted from an ID token."""

    model_config = ConfigDict(frozen=True)

    sub: str
    email: str | None = None
    name: str | None = None
    given_name: str | None = None

    @property
    def first_name(self) -> str | None:
        """The name to greet the user with: Google's given name, else the first word of the name."""
        for candidate in (self.given_name, (self.name or "").split(" ")[0]):
            if candidate and candidate.strip():
                return candidate.strip()
        return None


class GoogleTokenVerifier(Protocol):
    """Protocol for verifying a Google GIS ID token."""

    async def verify(self, id_token: str) -> GoogleIdentity:
        """Verify id_token and return a GoogleIdentity, or raise 401 ApiError."""
        ...


class JwksGoogleVerifier:
    """Verify Google RS256 ID tokens against Google's cached JWKS endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._client_id = settings.GOOGLE_CLIENT_ID.strip()
        self._leeway = settings.JWT_LEEWAY_SECONDS
        self._jwk_client = jwt.PyJWKClient(_GOOGLE_JWKS_URL, cache_keys=True)

    def _verify_sync(self, id_token: str) -> GoogleIdentity:
        if not self._client_id:
            raise ApiError(
                code=ErrorCode.service_unavailable,
                status_code=503,
                message="Google sign-in is not configured.",
            )
        try:
            signing_key = self._jwk_client.get_signing_key_from_jwt(id_token)
            payload: dict[str, Any] = jwt.decode(
                id_token,
                signing_key.key,
                algorithms=["RS256"],
                audience=self._client_id,
                leeway=self._leeway,
                options={"require": ["exp", "iat", "sub", "aud", "iss"]},
            )
            iss = payload.get("iss")
            if iss not in _GOOGLE_ISSUERS:
                raise ValueError("Invalid issuer")
            if payload.get("email_verified") is not True:
                raise ValueError("Unverified email")
            sub = payload.get("sub")
            if not isinstance(sub, str) or not sub.strip():
                raise ValueError("Missing sub")
            email = payload.get("email")
            name = payload.get("name")
            given_name = payload.get("given_name")
            return GoogleIdentity(
                sub=sub.strip(),
                email=email if isinstance(email, str) else None,
                name=name if isinstance(name, str) else None,
                given_name=given_name if isinstance(given_name, str) else None,
            )
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(
                code=ErrorCode.unauthorized,
                status_code=401,
                message="Invalid Google credential.",
            ) from exc

    async def verify(self, id_token: str) -> GoogleIdentity:
        """Verify Google ID token in a worker thread without blocking the event loop."""
        return await asyncio.to_thread(self._verify_sync, id_token)

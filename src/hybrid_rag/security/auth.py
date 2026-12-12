import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from hybrid_rag.config import get_settings

bearer_scheme = HTTPBearer(auto_error=False)


class AuthContext(BaseModel):
    """Derived server-side from the API key. Never trust a caller-supplied scope."""

    allowed_scopes: list[str]


def get_auth_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthContext:
    settings = get_settings()
    if not settings.api_key or credentials is None or not secrets.compare_digest(
        credentials.credentials, settings.api_key
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
    # Single shared key in v1 — every authenticated caller gets the "public" scope.
    # Extend to per-key scopes here if/when real multi-tenant access arrives.
    return AuthContext(allowed_scopes=["public"])

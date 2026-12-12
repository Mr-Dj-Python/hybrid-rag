import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from hybrid_rag.config import get_settings
from hybrid_rag.observability.metrics import auth_failure_total

bearer_scheme = HTTPBearer(auto_error=False)


class AuthContext(BaseModel):
    """Derived server-side from the API key. Never trust a caller-supplied scope."""

    allowed_scopes: list[str]


def get_auth_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthContext:
    settings = get_settings()
    if credentials is None:
        auth_failure_total.labels(reason="missing_key").inc()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
    if not settings.api_key or not secrets.compare_digest(credentials.credentials, settings.api_key):
        auth_failure_total.labels(reason="invalid_key").inc()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
    # Single shared key in v1 — every authenticated caller gets the "public" scope.
    # Extend to per-key scopes here if/when real multi-tenant access arrives.
    return AuthContext(allowed_scopes=["public"])


def verify_metrics_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> None:
    """Gates /metrics with its own token (metrics_api_key), separate from the
    client-facing api_key — Prometheus only needs read access to metrics,
    never the ability to call /ingest or /query."""
    settings = get_settings()
    if credentials is None:
        auth_failure_total.labels(reason="missing_key").inc()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing metrics token")
    if not settings.metrics_api_key or not secrets.compare_digest(
        credentials.credentials, settings.metrics_api_key
    ):
        auth_failure_total.labels(reason="invalid_key").inc()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing metrics token")

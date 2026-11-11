"""FastAPI Route Handlers."""

from backend.api.routers import health, targets, preprocessing, similarity

__all__ = ["health", "targets", "preprocessing", "similarity"]

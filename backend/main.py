"""
DrugAffinity Platform — Main FastAPI Application Entrypoint.

Starts the REST API server, registers modular routers, enables CORS,
and serves interactive Swagger UI documentation at /docs.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routers import health, predictions, preprocessing, similarity, targets
from backend.core.config import settings


def create_app() -> FastAPI:
    """Application factory for FastAPI."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Enable Cross-Origin Resource Sharing (CORS) for future frontend integration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register root health check
    app.include_router(health.router)

    # Register API routers under /api
    app.include_router(health.router, prefix=settings.api_prefix)
    app.include_router(targets.router, prefix=settings.api_prefix)
    app.include_router(preprocessing.router, prefix=settings.api_prefix)
    app.include_router(similarity.router, prefix=settings.api_prefix)
    app.include_router(predictions.router, prefix=settings.api_prefix)

    @app.get("/", tags=["Root"])
    def root():
        """Welcome endpoint linking to interactive API documentation."""
        return {
            "message": "Welcome to DrugAffinity AI-Assisted Drug Discovery API",
            "version": settings.app_version,
            "docs_url": "/docs",
            "redoc_url": "/redoc",
            "health_check": "/health",
            "targets_url": f"{settings.api_prefix}/targets",
            "preprocessing_status_url": f"{settings.api_prefix}/preprocessing/status",
            "preprocessing_report_url": f"{settings.api_prefix}/preprocessing/report",
            "similarity_screen_url": f"{settings.api_prefix}/similarity/screen",
            "similarity_status_url": f"{settings.api_prefix}/similarity/status",
            "similarity_depict_url": f"{settings.api_prefix}/similarity/depict",
            "default_reference_url": f"{settings.api_prefix}/similarity/default-reference",
            "predictions_predict_url": f"{settings.api_prefix}/predictions/predict",
            "predictions_model_status_url": f"{settings.api_prefix}/predictions/model-status",
        }

    return app


# Application instance used by uvicorn
app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)


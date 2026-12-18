"""
DrugAffinity Platform — Main FastAPI Application Entrypoint.

Starts the REST API server, registers modular routers, enables CORS,
and serves interactive Swagger UI documentation at /docs.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routers import biology, datasets, design, diversity, health, multitask, predictions, preprocessing, representations, screening, similarity, targets, v3_pipeline, validation
from backend.api.schemas.similarity import ProblemDetail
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
    app.include_router(screening.router, prefix=settings.api_prefix)
    app.include_router(design.router, prefix=settings.api_prefix)
    app.include_router(datasets.router, prefix=settings.api_prefix)
    app.include_router(representations.router, prefix=settings.api_prefix)
    app.include_router(biology.router, prefix=settings.api_prefix)
    app.include_router(multitask.router, prefix=settings.api_prefix)
    app.include_router(validation.router, prefix=settings.api_prefix)
    app.include_router(diversity.router, prefix=settings.api_prefix)
    app.include_router(v3_pipeline.router, prefix=settings.api_prefix)

    predictions_prefix = f"{settings.api_prefix}/predictions"
    screening_prefix = f"{settings.api_prefix}/screening"
    design_prefix = f"{settings.api_prefix}/design"
    repr_prefix = f"{settings.api_prefix}/representations"
    bio_prefix = f"{settings.api_prefix}/biology"
    mt_prefix = f"{settings.api_prefix}/multitask"

    @app.exception_handler(RequestValidationError)
    async def prediction_validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        if (
            request.url.path.startswith(predictions_prefix)
            or request.url.path.startswith(screening_prefix)
            or request.url.path.startswith(design_prefix)
            or request.url.path.startswith(repr_prefix)
            or request.url.path.startswith(bio_prefix)
            or request.url.path.startswith(mt_prefix)
        ):
            problem = ProblemDetail(
                type="https://drugaffinity.org/errors/request-validation-error",
                title="Request Validation Error",
                status=422,
                detail=str(exc.errors()),
                instance=str(request.url.path),
                code="REQUEST_VALIDATION_ERROR",
            )
            return JSONResponse(
                status_code=422,
                content={"detail": problem.model_dump()},
                media_type="application/problem+json",
            )
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors()},
        )

    @app.exception_handler(HTTPException)
    async def prediction_http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        if (
            request.url.path.startswith(predictions_prefix)
            or request.url.path.startswith(screening_prefix)
            or request.url.path.startswith(design_prefix)
            or request.url.path.startswith(repr_prefix)
            or request.url.path.startswith(bio_prefix)
            or request.url.path.startswith(mt_prefix)
        ):
            if isinstance(exc.detail, dict):
                content = {"detail": exc.detail}
            else:
                problem = ProblemDetail(
                    type="https://drugaffinity.org/errors/http-error",
                    title="Request Error",
                    status=exc.status_code,
                    detail=str(exc.detail),
                    instance=str(request.url.path),
                    code=f"HTTP_{exc.status_code}",
                )
                content = {"detail": problem.model_dump()}
            return JSONResponse(
                status_code=exc.status_code,
                content=content,
                media_type="application/problem+json",
            )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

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
            "predictions_batch_url": f"{settings.api_prefix}/predictions/batch",
            "predictions_batch_csv_url": f"{settings.api_prefix}/predictions/batch-csv",
            "predictions_export_url": f"{settings.api_prefix}/predictions/export",
            "screening_targets_url": f"{settings.api_prefix}/screening/targets",
            "screening_run_url": f"{settings.api_prefix}/screening/run",
            "design_status_url": f"{settings.api_prefix}/design/status",
            "design_generate_url": f"{settings.api_prefix}/design/generate",
            "datasets_audit_url": f"{settings.api_prefix}/datasets/audit",
            "datasets_library_summary_url": f"{settings.api_prefix}/datasets/library-summary",
            "representations_analyze_url": f"{settings.api_prefix}/representations/analyze",
            "biology_egfr_structures_url": f"{settings.api_prefix}/biology/egfr/structures",
            "biology_egfr_profile_url": f"{settings.api_prefix}/biology/egfr/profile",
            "multitask_status_url": f"{settings.api_prefix}/multitask/status",
            "multitask_predict_url": f"{settings.api_prefix}/multitask/predict",
            "validation_reliability_url": f"{settings.api_prefix}/validation/reliability-bins",
            "validation_prospective_url": f"{settings.api_prefix}/validation/prospective-outcomes",
            "v3_pipeline_run_url": f"{settings.api_prefix}/v3/pipeline/run",
            "v3_pipeline_benchmarks_url": f"{settings.api_prefix}/v3/pipeline/benchmarks",
        }

    return app


# Application instance used by uvicorn
app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)


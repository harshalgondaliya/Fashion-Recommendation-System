from fastapi import FastAPI

app = FastAPI(
    title="AI-Powered Fashion Recommendation System",
    description=(
        "Fashion showroom catalogue and outfit recommendation API. "
        "Recommendation functionality will be integrated in later modules."
    ),
    version="0.1.0",
)


@app.get("/", tags=["General"])
def root():
    return {
        "message": "Fashion Showroom API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["Health"])
def health():
    # Basic process health only. Dependency checks will be added later.
    return {
        "status": "ok",
        "service": "fashion-showroom-api",
    }

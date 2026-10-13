from fastapi import FastAPI

from app.api.routes.predictions import router as predictions_router

app = FastAPI(
    title="Education API",
    version="0.1.0",
    description="Education app backend — learning-outcome prediction.",
)

app.include_router(predictions_router)


@app.get("/")
def root():
    return {"service": "education-backend", "status": "ok"}
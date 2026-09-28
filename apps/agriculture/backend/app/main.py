"""FastAPI entrypoint for the agriculture application."""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.agriculture.backend.app.api.routes.predictions import router as predictions_router

app = FastAPI(
    title="Agriculture Intelligence API",
    version="0.1.0",
    description="Disease-region analysis for exported Blender field renders.",
)

frontend_origins = os.getenv(
    "AGRICULTURE_FRONTEND_ORIGINS", "http://localhost:5173"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in frontend_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(predictions_router, prefix="/api/v1")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

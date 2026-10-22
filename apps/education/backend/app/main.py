from fastapi import FastAPI
from app.api.routes.predictions import router as predictions_router
from app.api.routes.students import router as students_router
from app.api.routes.timeseries import router as timeseries_router

app = FastAPI(
    title="Education API",
    version="0.1.0",
    description="Education app backend — learning-outcome prediction.",
)

app.include_router(predictions_router)
app.include_router(students_router)
app.include_router(timeseries_router)


@app.get("/")
def root():
    return {"service": "education-backend", "status": "ok"}
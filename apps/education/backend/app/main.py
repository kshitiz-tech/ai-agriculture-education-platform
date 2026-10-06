from fastapi import FastAPI

app = FastAPI(
    title="Education API",
    version="0.1.0",
    description="Education app backend — learning-outcome prediction.",
)


@app.get("/")
def root():
    return {"service": "education-backend", "status": "ok"}
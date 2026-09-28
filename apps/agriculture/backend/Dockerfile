FROM python:3.12-slim

WORKDIR /workspace
COPY apps/agriculture/backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY apps ./apps

EXPOSE 8000
CMD ["uvicorn", "apps.agriculture.backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

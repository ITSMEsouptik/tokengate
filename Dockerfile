FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# The lock pins every package, dependencies of dependencies included, with hashes: the
# image gets exactly what CI tested.
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY app ./app

# Run as a non-root user: a compromised process gets no write access to the image.
RUN useradd --create-home --uid 10001 gateway
USER gateway

# Cloud Run injects PORT; default to 8080 for local runs.
CMD ["sh", "-c", "exec uvicorn app.main:app_factory --factory --host 0.0.0.0 --port ${PORT:-8080}"]

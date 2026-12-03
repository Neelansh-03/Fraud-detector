# The serving image. It runs the API by default; docker-compose also runs the app from it.
FROM python:3.14-slim

# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FRAUD_MODEL_ROOT=app/demo

WORKDIR /srv

# Packages first: this slow step is reused until the package list changes.
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY config.yaml ./
COPY src/ src/
COPY app/ app/

# Run as an ordinary user, so a bug in the app cannot change the container's system.
RUN useradd --create-home --uid 1000 fraud && mkdir logs && chown fraud logs
USER fraud

EXPOSE 8000 8501
# uvicorn's own access lines are switched off: the API logs each request as JSON itself.
# Hosts such as Render say which port to use in PORT; 8000 otherwise. The shell form is needed
# to read it, and exec makes uvicorn the main process, so stop signals reach it.
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]

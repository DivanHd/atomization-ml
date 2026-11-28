
FROM python:3.10-slim


WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*


COPY pyproject.toml ./

COPY src/ ./src/
COPY scripts/ ./scripts/


RUN pip install --no-cache-dir uv


RUN uv sync --no-dev

RUN chmod +x scripts/run.sh


RUN mkdir -p data models results


ENTRYPOINT ["bash", "scripts/run.sh"]

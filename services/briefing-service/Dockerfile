# Locus briefing-service (scaffold - service code arrives in Phase 1 task 8)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

EXPOSE 8002

CMD ["python", "-m", "locus.briefing.main"]

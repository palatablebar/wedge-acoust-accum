FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

CMD ["python3", "-m", "wedge_acoust_accum.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]

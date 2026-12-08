FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIANO_BOOTH_DB=/app/data/piano_booth.sqlite3 \
    PIANO_POLICY_PATH=/app/configs/conservatory_rank_policy.json \
    PIANO_SEED_PATH=/app/configs/piano_booth_seed.json \
    PIANO_LEDGER_EXPORT=/app/data/ledger_export.json

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "piano_booth_rank.server", "--host", "0.0.0.0", "--port", "8000"]

# Locus

Locus is a distributed, AWS-native engine for **spatio-temporal anomaly
detection and emergency triage** in public safety. It ingests urban signals
(emergency calls, traffic sensor readings, urban alerts), aggregates them into
anonymized H3 geospatial cells, maintains sliding-window statistics per cell,
runs a two-stage ML pipeline (fast tabular filter, then a deep autoencoder),
and produces structured situational briefings for human control-room
operators — for critical-severity incidents only.

## Non-negotiable principles

- **Privacy by design.** The ingestion service is the single trust boundary.
  Only aggregated, anonymized H3-cell telemetry (`h3_cell_id`, signal type,
  timestamp, coarse severity hint, derived aggregates) crosses it. Zero PII
  is collected, stored, or logged at any stage. There is no facial
  recognition, no biometric processing, and no configuration that can enable
  individual-level data processing.
- **Human in the loop.** Locus **supports** operator decisions; it never
  autonomously dispatches, notifies field units, or takes any action. Every
  briefing carries an explicit `decision_required_by_human` marker.

## Architecture summary

```
Producers / Simulator
        │
        ▼
Ingestion Service (FastAPI + Pydantic v2)     ← privacy trust boundary
        │  valid: publish to Kinesis (partition key = h3_cell_id)
        │  invalid: HTTP 422 / DLQ after retries
        ▼
Triage ML Service (consumer)
        ├─ idempotent space-time deduplication (DynamoDB conditional writes)
        ├─ per-cell sliding-window statistics (striped locks, low contention)
        ├─ Stage 1: Scikit-learn tabular filter (< 5 ms p95)
        ├─ Stage 2: Keras autoencoder (MEDIUM / CRITICAL bands)
        ├─ hot state in DynamoDB, cold history as Parquet on S3
        ▼
Briefing Service (critical incidents only)
        ├─ AWS Bedrock natural-language summary (anonymized aggregates only)
        └─ deterministic local fallback
        ▼
Human operator (decision support only)
```

All production infrastructure is defined as code in AWS CDK (Python); the
entire system is testable locally with **LocalStack** and Docker Compose —
no AWS credentials, no cost.

## Repository layout

- `src/locus/` — the `locus` Python package: `shared` (contracts),
  `ingestion`, `triage`, `briefing`, `data_pipeline` (Medallion), `ml`
  (two-stage pipeline)
- `services/` — per-service Dockerfiles (ingestion-service,
  triage-ml-service, briefing-service)
- `infra/` — AWS CDK application (Python)
- `deploy/` — LocalStack Docker Compose environment
- `scripts/` — training and operational scripts
- `tools/` — urban event simulator and benchmarks
- `tests/` — unit, property-based (Hypothesis), and integration tests
- `artifacts/` — trained model artifacts (git-ignored)

## Running locally (from a clean checkout)

Requires: Python 3.10+, [uv](https://docs.astral.sh/uv/), Docker.

```bash
make install     # create .venv and install all dependencies
make local-up    # start LocalStack (Kinesis, DynamoDB, S3, SQS) via Compose
make simulate    # run the urban event simulator against the local stack
make test        # run the pytest suite
make lint        # ruff lint + format check
```

The documented full runbook is: `make local-up && make simulate && make test`.

Additional targets: `make train` (training with leave-one-zone-out spatial
validation), `make bench-locks` (striped vs global lock benchmark),
`make local-down`, `make clean`.

## Testing

```bash
make test                                       # fast suite
pytest -m slow                                  # long-running tests
pytest -m "localstack or integration"           # requires LocalStack
pytest -m "not slow and not integration"        # everything quick
```

Markers: `slow`, `integration`, `localstack`.

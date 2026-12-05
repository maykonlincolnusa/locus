# deploy/ — deployment documentation

The local LocalStack environment lives at the repo root:

- `docker-compose.yml` — LocalStack 3 (Kinesis, DynamoDB, S3, SQS) on the edge
  port 4566, with a persistence volume and a `/_localstack/health` healthcheck.
- `make local-up` starts the container, waits for health, then runs the
  idempotent provisioner `scripts/provision_localstack.py` (stream
  `locus-signals`, the Locus DynamoDB tables with `expires_at` TTL, buckets
  `locus-lake` / `locus-artifacts`, DLQs `locus-dlq` / `locus-silver-dlq`).
- `make local-down` tears it down.

Integration tests are tagged `localstack` and skip cleanly when the LocalStack
endpoint is unreachable.

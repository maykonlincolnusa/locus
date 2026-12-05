"""Idempotent LocalStack provisioning for the Locus local environment.

Creates, against LocalStack (edge endpoint http://localhost:4566, us-east-1,
dummy credentials — never real AWS):

* Kinesis stream ``locus-signals`` (8 shards)
* DynamoDB tables (see ``TABLES``) with the key schemas from the design and
  the ``expires_at`` TTL attribute enabled on every table
* S3 buckets ``locus-lake`` and ``locus-artifacts``
* SQS dead-letter queues ``locus-dlq`` and ``locus-silver-dlq`` with a
  redrive-allow policy (sources attach their redrive policies when the
  application queues are created)

Every operation is idempotent: re-running against an already-provisioned
LocalStack is a no-op that reports existing resources.

Usage::

    .venv/bin/python scripts/provision_localstack.py

Environment overrides: ``AWS_ENDPOINT_URL`` (default
``http://localhost:4566``), ``AWS_REGION`` (default ``us-east-1``).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any

import boto3
from botocore.exceptions import ClientError

ENDPOINT = os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566")
REGION = os.environ.get("AWS_REGION", "us-east-1")
DUMMY_CREDS = {
    "aws_access_key_id": "test",
    "aws_secret_access_key": "test",
    "aws_session_token": "test",
}
READY_TIMEOUT_S = float(os.environ.get("LOCUS_PROVISION_TIMEOUT_S", "120"))

STREAM_NAME = "locus-signals"
STREAM_SHARD_COUNT = 8

BUCKETS = ("locus-lake", "locus-artifacts")

# DLQs; application (source) queues attach redrive policies pointing here.
QUEUES = ("locus-dlq", "locus-silver-dlq")
REDRIVE_ALLOW_POLICY = {"maxReceiveCount": "5"}

# DynamoDB tables: name -> creation spec (key schema + optional GSI),
# per the Locus design (single-key tables use only a partition key).
TABLES: dict[str, dict[str, Any]] = {
    # Hot Incident state: pk=INC#{h3_cell_id}, sk=SIG#{signal_type}#TB#{time_bucket}
    "locus-incidents": {
        "keys": [("pk", "HASH"), ("sk", "RANGE")],
    },
    # Idempotency ledger: pk=DK#{h3_cell_id}#{signal_type}#{time_bucket}, sk=K
    "locus-dedup": {
        "keys": [("pk", "HASH"), ("sk", "RANGE")],
    },
    # Per-shard consumer checkpoints (Kinesis sequence numbers).
    "locus-checkpoints": {
        "keys": [("pk", "HASH")],
    },
    # Online feature store: pk=INC#{incident_id}, sk=FEAT, GSI by cell.
    "locus-features": {
        "keys": [("pk", "HASH"), ("sk", "RANGE")],
        "gsi": {
            "index_name": "by-cell",
            "keys": [("h3_cell_id", "HASH"), ("bucket_start", "RANGE")],
        },
    },
    # Latest WindowStats per cell (durable mirror of the aggregator).
    "locus-window-snapshots": {
        "keys": [("pk", "HASH")],
    },
    # Briefing records: pk=BR#{incident_id}, sk=V#{trace_id}
    "locus-briefings": {
        "keys": [("pk", "HASH"), ("sk", "RANGE")],
    },
    # Briefing audit entries: pk=AU#{incident_id}, sk={generated_at}#{trace_id}
    "locus-briefing-audit": {
        "keys": [("pk", "HASH"), ("sk", "RANGE")],
    },
}

TTL_ATTRIBUTE = "expires_at"


def client(service_name: str) -> Any:
    return boto3.client(
        service_name,
        endpoint_url=ENDPOINT,
        region_name=REGION,
        **DUMMY_CREDS,
    )


def _localstack_health_ok() -> bool:
    try:
        with urllib.request.urlopen(f"{ENDPOINT}/_localstack/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def wait_until_ready(timeout_s: float = READY_TIMEOUT_S) -> None:
    """Retry until LocalStack answers on its health endpoint."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _localstack_health_ok():
            return
        time.sleep(1.0)
    msg = f"LocalStack not healthy at {ENDPOINT} within {timeout_s:.0f}s"
    raise RuntimeError(msg)


def ensure_stream(kinesis: Any) -> str:
    """Create the locus-signals stream if missing; wait until ACTIVE."""
    status = "exists"
    try:
        kinesis.describe_stream(StreamName=STREAM_NAME)
    except ClientError as err:
        if err.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        kinesis.create_stream(
            StreamName=STREAM_NAME,
            ShardCount=STREAM_SHARD_COUNT,
        )
        status = "created"
    # LocalStack activates streams almost immediately; loop for real AWS parity.
    for _ in range(60):
        resp = kinesis.describe_stream(StreamName=STREAM_NAME)
        if resp["StreamDescription"]["StreamStatus"] == "ACTIVE":
            print(f"kinesis: stream {STREAM_NAME!r} {status} and ACTIVE")
            return resp["StreamDescription"]["StreamARN"]
        time.sleep(1.0)
    msg = f"stream {STREAM_NAME!r} never became ACTIVE"
    raise RuntimeError(msg)


def _key_schema(keys: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"AttributeName": name, "KeyType": kind} for name, kind in keys]


def _attribute_definitions(spec: dict[str, Any]) -> list[dict[str, str]]:
    names: set[str] = {name for name, _ in spec["keys"]}
    if "gsi" in spec:
        names |= {name for name, _ in spec["gsi"]["keys"]}
    return [{"AttributeName": n, "AttributeType": "S"} for n in sorted(names)]


def ensure_table(dynamodb: Any, table_name: str, spec: dict[str, Any]) -> str:
    """Create the table if missing; enable the expires_at TTL idempotently."""
    status = "exists"
    try:
        dynamodb.describe_table(TableName=table_name)
    except ClientError as err:
        if err.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        kwargs: dict[str, Any] = {
            "TableName": table_name,
            "KeySchema": _key_schema(spec["keys"]),
            "AttributeDefinitions": _attribute_definitions(spec),
            "BillingMode": "PAY_PER_REQUEST",
        }
        if "gsi" in spec:
            kwargs["GlobalSecondaryIndexes"] = [
                {
                    "IndexName": spec["gsi"]["index_name"],
                    "KeySchema": _key_schema(spec["gsi"]["keys"]),
                    "Projection": {"ProjectionType": "ALL"},
                }
            ]
        dynamodb.create_table(**kwargs)
        status = "created"
    waiter = dynamodb.get_waiter("table_exists")
    waiter.wait(TableName=table_name, WaiterConfig={"Delay": 1, "MaxAttempts": 60})

    ttl = dynamodb.describe_time_to_live(TableName=table_name)
    if ttl.get("TimeToLiveDescription", {}).get("TimeToLiveStatus") not in (
        "ENABLING",
        "ENABLED",
    ):
        dynamodb.update_time_to_live(
            TableName=table_name,
            TimeToLiveSpecification={"Enabled": True, "AttributeName": TTL_ATTRIBUTE},
        )
    print(f"dynamodb: table {table_name!r} {status}, TTL '{TTL_ATTRIBUTE}' enabled")
    return f"arn:aws:dynamodb:{REGION}:000000000000:table/{table_name}"


def ensure_bucket(s3: Any, bucket: str) -> None:
    status = "exists"
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)
        status = "created"
    print(f"s3: bucket {bucket!r} {status}")


def ensure_queue(sqs: Any, queue_name: str) -> str:
    """Create the queue if missing and (re)apply its redrive-allow policy."""
    try:
        url = sqs.get_queue_url(QueueName=queue_name)["QueueUrl"]
        status = "exists"
    except ClientError:
        url = sqs.create_queue(
            QueueName=queue_name,
            Attributes={
                "RedriveAllowPolicy": json.dumps(REDRIVE_ALLOW_POLICY),
            },
        )["QueueUrl"]
        status = "created"
        print(f"sqs: queue {queue_name!r} {status}")
        return url
    # Idempotently (re)apply the redrive allow policy on pre-existing queues.
    sqs.set_queue_attributes(
        QueueUrl=url,
        Attributes={"RedriveAllowPolicy": json.dumps(REDRIVE_ALLOW_POLICY)},
    )
    print(f"sqs: queue {queue_name!r} {status} (redrive-allow policy applied)")
    return url


def main() -> int:
    wait_until_ready()
    kinesis = client("kinesis")
    dynamodb = client("dynamodb")
    s3 = client("s3")
    sqs = client("sqs")

    ensure_stream(kinesis)
    for name, spec in TABLES.items():
        ensure_table(dynamodb, name, spec)
    for bucket in BUCKETS:
        ensure_bucket(s3, bucket)
    for queue in QUEUES:
        ensure_queue(sqs, queue)

    print("provisioning complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

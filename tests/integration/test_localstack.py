"""Integration tests for the LocalStack environment.

Marked ``localstack``; skipped cleanly when the LocalStack edge endpoint is
not reachable (e.g. no Docker on the machine). Run with::

    make local-up
    .venv/bin/pytest -m localstack tests/integration/test_localstack.py
    make local-down

Validates the topology provisioned by ``scripts/provision_localstack.py``.
"""

from __future__ import annotations

import os
import urllib.request

import boto3
import pytest

ENDPOINT = os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566")
REGION = os.environ.get("AWS_REGION", "us-east-1")
DUMMY_CREDS = {
    "aws_access_key_id": "test",
    "aws_secret_access_key": "test",
    "aws_session_token": "test",
}

STREAM_NAME = "locus-signals"
TABLES = (
    "locus-incidents",
    "locus-dedup",
    "locus-checkpoints",
    "locus-features",
    "locus-window-snapshots",
    "locus-briefings",
    "locus-briefing-audit",
)
BUCKETS = ("locus-lake", "locus-artifacts")
QUEUES = ("locus-silver-dlq", "locus-dlq")


def _localstack_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{ENDPOINT}/_localstack/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def _client(service_name: str):
    return boto3.client(
        service_name,
        endpoint_url=ENDPOINT,
        region_name=REGION,
        **DUMMY_CREDS,
    )


pytestmark = [
    pytest.mark.localstack,
    pytest.mark.integration,
    pytest.mark.skipif(
        not _localstack_reachable(),
        reason=f"LocalStack not reachable at {ENDPOINT} (run `make local-up`)",
    ),
]


def test_kinesis_stream_locus_signals_exists_and_active():
    kinesis = _client("kinesis")
    description = kinesis.describe_stream(StreamName=STREAM_NAME)["StreamDescription"]
    assert description["StreamStatus"] == "ACTIVE"
    assert description["StreamName"] == STREAM_NAME
    assert len(description["Shards"]) == 8


def test_dynamodb_tables_exist():
    dynamodb = _client("dynamodb")
    existing = {
        item["TableName"]
        for page in dynamodb.get_paginator("list_tables").paginate()
        for item in page.get("TableNames", [])
        if isinstance(item, str)
    }
    for table in TABLES:
        assert table in existing, f"missing DynamoDB table {table!r}"
        desc = dynamodb.describe_table(TableName=table)["Table"]
        assert desc["TableStatus"] == "ACTIVE"


def test_dynamodb_ttl_enabled():
    dynamodb = _client("dynamodb")
    for table in TABLES:
        ttl = dynamodb.describe_time_to_live(TableName=table)["TimeToLiveDescription"]
        assert ttl.get("TimeToLiveStatus") in ("ENABLED", "ENABLING"), table
        assert ttl.get("AttributeName") == "expires_at", table


def test_s3_buckets_exist():
    s3 = _client("s3")
    buckets = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    for bucket in BUCKETS:
        assert bucket in buckets, f"missing S3 bucket {bucket!r}"


def test_sqs_locus_silver_dlq_exists():
    sqs = _client("sqs")
    for queue in QUEUES:
        url = sqs.get_queue_url(QueueName=queue)["QueueUrl"]
        assert queue in url

"""Medallion Data Pipeline (Bronze -> Silver -> Gold) for Locus.

Supports both a zero-dependency local filesystem/in-memory backend (for fast
unit/property tests and local ML training) and an AWS/LocalStack backend
backed by S3, SQS, and DynamoDB.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import h3
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from locus.data_pipeline.features import (
    FEATURE_NAMES,
    CanonicalIncident,
    CellHistory,
    FeatureVector,
    extract_features,
    make_incident_id,
)
from locus.ingestion.anonymize import DEFAULT_BBOX, DEFAULT_H3_RESOLUTION, BoundingBox
from locus.shared.schemas import SignalType

SENSOR_MIN_VALUE = 0.0
SENSOR_MAX_VALUE = 250.0


class RawSignalContract(BaseModel):
    """Pre-aggregation Silver validation contract for raw urban events."""

    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(min_length=1)
    event_time: datetime
    lat: float | None = None
    lon: float | None = None
    h3_cell_id: str | None = None
    signal_type: SignalType
    severity_hint: int | None = Field(default=None, ge=1, le=5)
    sensor_value: float | None = None
    source: str = Field(default="unknown", min_length=1)

    @field_validator("sensor_value")
    @classmethod
    def _validate_sensor_range(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if not math.isfinite(v) or not (SENSOR_MIN_VALUE <= v <= SENSOR_MAX_VALUE):
            raise ValueError(
                f"sensor_outlier: sensor_value={v} outside [{SENSOR_MIN_VALUE}, {SENSOR_MAX_VALUE}]"
            )
        return v


@dataclass(frozen=True)
class BronzeResult:
    source_id: str
    batch_id: str
    event_count: int
    object_key: str
    manifest_key: str
    replayed: bool
    written: bool


@dataclass(frozen=True)
class DlqEnvelope:
    event_id: str
    reason: str
    detail: str
    h3_cell_id: str | None
    ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "reason": self.reason,
            "detail": self.detail,
            "h3_cell_id": self.h3_cell_id,
            "ts": self.ts,
        }


@dataclass(frozen=True)
class SilverResult:
    n_input: int
    n_valid: int
    n_dlq: int
    dlq_by_reason: dict[str, int]
    n_deduplicated_reports: int
    n_canonical_incidents: int
    incidents: list[CanonicalIncident]
    parquet_keys: list[str]
    dlq_envelopes: list[DlqEnvelope] = field(default_factory=list)


@dataclass(frozen=True)
class GoldResult:
    n_gold_rows: int
    feature_vectors: list[FeatureVector]
    parquet_keys: list[str]
    online_keys: list[str]


class StorageBackend(Protocol):
    """Backend abstraction across local disk/memory and AWS/LocalStack."""

    def object_exists(self, key: str) -> bool: ...
    def put_bytes(self, key: str, data: bytes) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def list_keys(self, prefix: str) -> list[str]: ...
    def send_dlq(self, envelope: DlqEnvelope) -> None: ...
    def put_online_feature(self, fv: FeatureVector, ttl_days: int = 7) -> str: ...
    def get_online_feature(self, incident_id: str) -> FeatureVector | None: ...


class LocalStorageBackend:
    """Local filesystem + in-memory storage backend for deterministic tests/training."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.dlq_messages: list[dict[str, Any]] = []
        self.online_features: dict[str, dict[str, Any]] = {}

    def _path(self, key: str) -> Path:
        return self.root / key

    def object_exists(self, key: str) -> bool:
        return self._path(key).exists()

    def put_bytes(self, key: str, data: bytes) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def list_keys(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.exists():
            return []
        if base.is_file():
            return [prefix]
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def send_dlq(self, envelope: DlqEnvelope) -> None:
        self.dlq_messages.append(envelope.to_dict())

    def put_online_feature(self, fv: FeatureVector, ttl_days: int = 7) -> str:
        pk = f"INC#{fv.incident_id}"
        self.online_features[pk] = {
            "pk": pk,
            "sk": "FEAT",
            "incident_id": fv.incident_id,
            "h3_cell_id": fv.h3_cell_id,
            "bucket_start": fv.bucket_start.astimezone(UTC).isoformat(),
            "values": dict(fv.values),
            "label": fv.label,
            "expires_at": int(
                (fv.bucket_start.astimezone(UTC) + timedelta(days=ttl_days)).timestamp()
            ),
        }
        return pk

    def get_online_feature(self, incident_id: str) -> FeatureVector | None:
        item = self.online_features.get(f"INC#{incident_id}")
        if item is None:
            return None
        return FeatureVector(
            incident_id=item["incident_id"],
            h3_cell_id=item["h3_cell_id"],
            bucket_start=datetime.fromisoformat(item["bucket_start"]),
            values=dict(item["values"]),
            label=item["label"],
        )


class AwsStorageBackend:
    """AWS / LocalStack storage backend using S3, SQS, and DynamoDB."""

    def __init__(
        self,
        s3: Any,
        sqs: Any,
        dynamodb: Any,
        *,
        lake_bucket: str = "locus-lake",
        dlq_queue_name: str = "locus-silver-dlq",
        online_table: str = "locus-features",
    ) -> None:
        self.s3 = s3
        self.sqs = sqs
        self.dynamodb = dynamodb
        self.lake_bucket = lake_bucket
        self.dlq_queue_name = dlq_queue_name
        self.online_table = online_table
        self._dlq_url: str | None = None

    def object_exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.lake_bucket, Key=key)
            return True
        except Exception:
            return False

    def put_bytes(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.lake_bucket, Key=key, Body=data)

    def get_bytes(self, key: str) -> bytes:
        resp = self.s3.get_object(Bucket=self.lake_bucket, Key=key)
        return bytes(resp["Body"].read())

    def list_keys(self, prefix: str) -> list[str]:
        paginator = self.s3.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.lake_bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(str(obj["Key"]))
        return sorted(keys)

    def _queue_url(self) -> str:
        if self._dlq_url is None:
            resp = self.sqs.get_queue_url(QueueName=self.dlq_queue_name)
            self._dlq_url = str(resp["QueueUrl"])
        return self._dlq_url

    def send_dlq(self, envelope: DlqEnvelope) -> None:
        self.sqs.send_message(
            QueueUrl=self._queue_url(),
            MessageBody=json.dumps(envelope.to_dict(), sort_keys=True),
        )

    def put_online_feature(self, fv: FeatureVector, ttl_days: int = 7) -> str:
        pk = f"INC#{fv.incident_id}"
        item: dict[str, Any] = {
            "pk": {"S": pk},
            "sk": {"S": "FEAT"},
            "incident_id": {"S": fv.incident_id},
            "h3_cell_id": {"S": fv.h3_cell_id},
            "bucket_start": {"S": fv.bucket_start.astimezone(UTC).isoformat()},
            "values": {"M": {k: {"N": str(Decimal(repr(v)))} for k, v in fv.values.items()}},
            "expires_at": {
                "N": str(
                    int((fv.bucket_start.astimezone(UTC) + timedelta(days=ttl_days)).timestamp())
                )
            },
        }
        if fv.label is not None:
            item["label"] = {"N": str(fv.label)}
        self.dynamodb.put_item(TableName=self.online_table, Item=item)
        return pk

    def get_online_feature(self, incident_id: str) -> FeatureVector | None:
        resp = self.dynamodb.get_item(
            TableName=self.online_table,
            Key={"pk": {"S": f"INC#{incident_id}"}, "sk": {"S": "FEAT"}},
        )
        item = resp.get("Item")
        if not item:
            return None
        values = {k: float(v["N"]) for k, v in item["values"]["M"].items()}
        label = int(item["label"]["N"]) if "label" in item else None
        return FeatureVector(
            incident_id=item["incident_id"]["S"],
            h3_cell_id=item["h3_cell_id"]["S"],
            bucket_start=datetime.fromisoformat(item["bucket_start"]["S"]),
            values={name: values[name] for name in FEATURE_NAMES},
            label=label,
        )


def _compute_batch_id(batch: list[dict[str, Any]]) -> str:
    event_ids = sorted(str(ev.get("event_id", idx)) for idx, ev in enumerate(batch))
    digest = hashlib.blake2b("|".join(event_ids).encode("utf-8"), digest_size=12)
    return digest.hexdigest()


def _classify_validation_error(exc: ValidationError, raw: Mapping[str, Any]) -> tuple[str, str]:
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()))
        err_type = str(err.get("type", "validation_error"))
        msg = str(err.get("msg", ""))
        if "sensor_outlier" in msg or loc == "sensor_value":
            return "sensor_outlier", f"{loc}: {msg}"
        if err_type in {"missing", "none_required"} or raw.get(loc) is None:
            return "null_not_allowed", f"missing or null field: {loc}"
        return err_type, f"{loc}: {msg}"
    return "validation_error", "contract validation failed"


@dataclass
class _OpenGroup:
    h3_cell_id: str
    signal_type: SignalType
    bucket_start: datetime
    first_event_time: datetime
    last_event_time: datetime
    seen_event_ids: set[str]
    sensor_values: list[float]
    severity_hints: list[int]
    labels: list[int]

    def add(
        self,
        *,
        event_id: str,
        event_time: datetime,
        sensor_value: float | None,
        severity_hint: int | None,
        label: int | None,
    ) -> bool:
        """Add event if ``event_id`` not already present in this group."""
        if event_id in self.seen_event_ids:
            return False
        self.seen_event_ids.add(event_id)
        if event_time < self.first_event_time:
            self.first_event_time = event_time
        if event_time > self.last_event_time:
            self.last_event_time = event_time
        if sensor_value is not None:
            self.sensor_values.append(sensor_value)
        if severity_hint is not None:
            self.severity_hints.append(severity_hint)
        if label is not None:
            self.labels.append(label)
        return True

    def freeze(self) -> CanonicalIncident:
        mean_sensor = (
            float(sum(self.sensor_values) / len(self.sensor_values)) if self.sensor_values else None
        )
        max_sev = max(self.severity_hints) if self.severity_hints else None
        agg_label = max(self.labels) if self.labels else None
        return CanonicalIncident(
            incident_id=make_incident_id(self.h3_cell_id, self.signal_type, self.bucket_start),
            h3_cell_id=self.h3_cell_id,
            signal_type=self.signal_type,
            bucket_start=self.bucket_start,
            first_event_time=self.first_event_time,
            last_event_time=self.last_event_time,
            report_count=len(self.seen_event_ids),
            mean_sensor_value=mean_sensor,
            severity_hint_max=max_sev,
            label=agg_label,
        )


class MedallionPipeline:
    """Bronze -> Silver -> Gold lakehouse pipeline with watermarked event-time dedup."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        dedup_window_s: int = 180,
        watermark_s: int = 300,
        bbox: BoundingBox = DEFAULT_BBOX,
    ) -> None:
        self.backend = backend
        self.dedup_window_s = dedup_window_s
        self.watermark_s = watermark_s
        self.bbox = bbox

    # ------------------------------------------------------------------
    # Bronze: append-only immutable raw landing + replay manifest
    # ------------------------------------------------------------------

    def bronze_append(self, batch: list[dict[str, Any]], source_id: str) -> BronzeResult:
        """Persist raw batch immutably; identical (source_id, batch_id) replays are no-ops."""
        batch_id = _compute_batch_id(batch)
        prefix = f"bronze/source={source_id}/batch={batch_id}"
        manifest_key = f"{prefix}/manifest.json"

        if self.backend.object_exists(manifest_key):
            manifest = json.loads(self.backend.get_bytes(manifest_key).decode("utf-8"))
            return BronzeResult(
                source_id=source_id,
                batch_id=batch_id,
                event_count=int(manifest["event_count"]),
                object_key=str(manifest["object_key"]),
                manifest_key=manifest_key,
                replayed=True,
                written=False,
            )

        now_iso = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        object_key = f"{prefix}/{now_iso}.json"
        payload_bytes = json.dumps(batch, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self.backend.put_bytes(object_key, payload_bytes)

        manifest_payload = {
            "source_id": source_id,
            "batch_id": batch_id,
            "ingestion_ts": datetime.now(UTC).isoformat(),
            "event_count": len(batch),
            "object_key": object_key,
            "event_ids": [str(ev.get("event_id", idx)) for idx, ev in enumerate(batch)],
        }
        self.backend.put_bytes(
            manifest_key,
            json.dumps(manifest_payload, indent=2, sort_keys=True).encode("utf-8"),
        )

        return BronzeResult(
            source_id=source_id,
            batch_id=batch_id,
            event_count=len(batch),
            object_key=object_key,
            manifest_key=manifest_key,
            replayed=False,
            written=True,
        )

    # ------------------------------------------------------------------
    # Silver: validation, event-time bucketing, watermark, dedup, Parquet
    # ------------------------------------------------------------------

    def _resolve_cell(self, contract: RawSignalContract) -> str | None:
        if (
            contract.h3_cell_id
            and len(contract.h3_cell_id) == 15
            and h3.is_valid_cell(contract.h3_cell_id)
        ):
            return contract.h3_cell_id
        if contract.lat is None or contract.lon is None:
            return None
        if not (math.isfinite(contract.lat) and math.isfinite(contract.lon)):
            return None
        if contract.lat == 0.0 or contract.lon == 0.0:
            return None
        if not (-90.0 <= contract.lat <= 90.0 and -180.0 <= contract.lon <= 180.0):
            return None
        if not self.bbox.contains(contract.lat, contract.lon):
            return None
        return h3.latlng_to_cell(contract.lat, contract.lon, DEFAULT_H3_RESOLUTION)

    def _emit_dlq(
        self,
        *,
        event_id: str,
        reason: str,
        detail: str,
        h3_cell_id: str | None,
        ts: datetime | None,
        dlq_counts: Counter[str],
        dlq_envelopes: list[DlqEnvelope],
    ) -> None:
        env = DlqEnvelope(
            event_id=event_id,
            reason=reason,
            detail=detail,
            h3_cell_id=h3_cell_id,
            ts=(ts or datetime.now(UTC)).astimezone(UTC).isoformat(),
        )
        self.backend.send_dlq(env)
        dlq_counts[reason] += 1
        dlq_envelopes.append(env)

    def silver_refine(
        self,
        events: Iterable[dict[str, Any]],
        *,
        labels_by_event_id: Mapping[str, int] | None = None,
        write_parquet: bool = True,
    ) -> SilverResult:
        """Validate, bucket by event time, enforce per-cell watermark, and deduplicate."""
        n_input = 0
        n_valid = 0
        dlq_counts: Counter[str] = Counter()
        dlq_envelopes: list[DlqEnvelope] = []

        max_event_time_seen: dict[str, datetime] = {}
        open_groups: dict[tuple[str, SignalType, datetime], _OpenGroup] = {}
        closed_groups: dict[tuple[str, SignalType, datetime], CanonicalIncident] = {}

        for raw in events:
            n_input += 1
            ev_id = str(raw.get("event_id") or f"unknown-{n_input}")

            try:
                contract = RawSignalContract.model_validate(raw)
            except ValidationError as exc:
                reason, detail = _classify_validation_error(exc, raw)
                self._emit_dlq(
                    event_id=ev_id,
                    reason=reason,
                    detail=detail,
                    h3_cell_id=None,
                    ts=None,
                    dlq_counts=dlq_counts,
                    dlq_envelopes=dlq_envelopes,
                )
                continue

            cell_id = self._resolve_cell(contract)
            if cell_id is None:
                self._emit_dlq(
                    event_id=ev_id,
                    reason="invalid_coordinates",
                    detail="coordinates missing, zero, or outside bbox",
                    h3_cell_id=None,
                    ts=contract.event_time,
                    dlq_counts=dlq_counts,
                    dlq_envelopes=dlq_envelopes,
                )
                continue

            ev_time = (
                contract.event_time.replace(tzinfo=UTC)
                if contract.event_time.tzinfo is None
                else contract.event_time.astimezone(UTC)
            )
            bucket_ts = (int(ev_time.timestamp()) // self.dedup_window_s) * self.dedup_window_s
            bucket_start = datetime.fromtimestamp(bucket_ts, tz=UTC)
            bucket_end = bucket_start + timedelta(seconds=self.dedup_window_s)
            group_key = (cell_id, contract.signal_type, bucket_start)

            prev_max = max_event_time_seen.get(cell_id)
            if prev_max is not None:
                watermark = prev_max - timedelta(seconds=self.watermark_s)
                if ev_time < watermark and watermark > bucket_end:
                    self._emit_dlq(
                        event_id=ev_id,
                        reason="late_event_beyond_watermark",
                        detail=f"event_time={ev_time.isoformat()} < watermark={watermark.isoformat()}",
                        h3_cell_id=cell_id,
                        ts=ev_time,
                        dlq_counts=dlq_counts,
                        dlq_envelopes=dlq_envelopes,
                    )
                    continue

            n_valid += 1
            label = labels_by_event_id.get(ev_id) if labels_by_event_id is not None else None

            if group_key in closed_groups:
                # Already frozen (only reachable if watermark == bucket_end boundary)
                continue

            group = open_groups.get(group_key)
            if group is None:
                group = _OpenGroup(
                    h3_cell_id=cell_id,
                    signal_type=contract.signal_type,
                    bucket_start=bucket_start,
                    first_event_time=ev_time,
                    last_event_time=ev_time,
                    seen_event_ids=set(),
                    sensor_values=[],
                    severity_hints=[],
                    labels=[],
                )
                open_groups[group_key] = group

            group.add(
                event_id=contract.event_id,
                event_time=ev_time,
                sensor_value=contract.sensor_value,
                severity_hint=contract.severity_hint,
                label=label,
            )

            # Advance cell watermark only via event time and close expired open buckets.
            if prev_max is None or ev_time > prev_max:
                max_event_time_seen[cell_id] = ev_time
                new_watermark = ev_time - timedelta(seconds=self.watermark_s)
                to_close = [
                    k
                    for k in open_groups
                    if k[0] == cell_id
                    and new_watermark > (k[2] + timedelta(seconds=self.dedup_window_s))
                ]
                for k in to_close:
                    closed_groups[k] = open_groups.pop(k).freeze()

        for k, grp in open_groups.items():
            closed_groups[k] = grp.freeze()

        incidents = sorted(
            closed_groups.values(),
            key=lambda inc: (inc.last_event_time, inc.h3_cell_id, inc.incident_id),
        )

        parquet_keys: list[str] = []
        if write_parquet and incidents:
            parquet_keys = self._write_silver_parquet(incidents)

        total_reports = sum(inc.report_count for inc in incidents)
        dedup_reduced = max(0, total_reports - len(incidents))

        return SilverResult(
            n_input=n_input,
            n_valid=n_valid,
            n_dlq=sum(dlq_counts.values()),
            dlq_by_reason=dict(sorted(dlq_counts.items())),
            n_deduplicated_reports=dedup_reduced,
            n_canonical_incidents=len(incidents),
            incidents=incidents,
            parquet_keys=parquet_keys,
            dlq_envelopes=dlq_envelopes,
        )

    def _write_silver_parquet(self, incidents: list[CanonicalIncident]) -> list[str]:
        grouped: dict[tuple[str, str], list[CanonicalIncident]] = defaultdict(list)
        for inc in incidents:
            dt_str = inc.bucket_start.astimezone(UTC).strftime("%Y-%m-%d")
            grouped[(dt_str, inc.h3_cell_id)].append(inc)

        keys: list[str] = []
        for (dt_str, cell_id), rows in sorted(grouped.items()):
            table = pa.Table.from_pylist(
                [
                    {
                        "incident_id": r.incident_id,
                        "h3_cell_id": r.h3_cell_id,
                        "signal_type": r.signal_type.value,
                        "bucket_start": r.bucket_start.astimezone(UTC).isoformat(),
                        "first_event_time": r.first_event_time.astimezone(UTC).isoformat(),
                        "last_event_time": r.last_event_time.astimezone(UTC).isoformat(),
                        "report_count": r.report_count,
                        "mean_sensor_value": r.mean_sensor_value,
                        "severity_hint_max": r.severity_hint_max,
                        "label": r.label,
                    }
                    for r in rows
                ]
            )
            sink = pa.BufferOutputStream()
            pq.write_table(table, sink)
            key = f"silver/dt={dt_str}/cell={cell_id}/part-0000.parquet"
            self.backend.put_bytes(key, sink.getvalue().to_pybytes())
            keys.append(key)
        return keys

    # ------------------------------------------------------------------
    # Gold: deterministic feature store (offline Parquet + online store)
    # ------------------------------------------------------------------

    def gold_materialize(
        self,
        canonical: list[CanonicalIncident],
        *,
        write_parquet: bool = True,
        write_online: bool = True,
    ) -> GoldResult:
        """Compute FeatureVectors once and write identically to Parquet and online store."""
        ordered = sorted(
            canonical,
            key=lambda inc: (inc.last_event_time, inc.h3_cell_id, inc.incident_id),
        )
        histories: dict[str, CellHistory] = defaultdict(CellHistory)
        vectors: list[FeatureVector] = []
        online_keys: list[str] = []

        for inc in ordered:
            hist = histories[inc.h3_cell_id]
            hist.observe(inc)
            fv = extract_features(inc, hist, now=inc.last_event_time)
            vectors.append(fv)
            if write_online:
                online_keys.append(self.backend.put_online_feature(fv))

        parquet_keys: list[str] = []
        if write_parquet and vectors:
            parquet_keys = self._write_gold_parquet(vectors)

        return GoldResult(
            n_gold_rows=len(vectors),
            feature_vectors=vectors,
            parquet_keys=parquet_keys,
            online_keys=online_keys,
        )

    def _write_gold_parquet(self, vectors: list[FeatureVector]) -> list[str]:
        grouped: dict[tuple[str, str], list[FeatureVector]] = defaultdict(list)
        for fv in vectors:
            dt_str = fv.bucket_start.astimezone(UTC).strftime("%Y-%m-%d")
            grouped[(dt_str, fv.h3_cell_id)].append(fv)

        keys: list[str] = []
        for (dt_str, cell_id), rows in sorted(grouped.items()):
            records = []
            for fv in rows:
                row: dict[str, Any] = {
                    "incident_id": fv.incident_id,
                    "h3_cell_id": fv.h3_cell_id,
                    "bucket_start": fv.bucket_start.astimezone(UTC).isoformat(),
                }
                row.update(fv.values)
                row["label"] = fv.label
                records.append(row)
            table = pa.Table.from_pylist(records)
            sink = pa.BufferOutputStream()
            pq.write_table(table, sink)
            key = f"gold/dt={dt_str}/cell={cell_id}/part-0000.parquet"
            self.backend.put_bytes(key, sink.getvalue().to_pybytes())
            keys.append(key)
        return keys

    def read_gold_parquet(self, keys: Iterable[str] | None = None) -> list[FeatureVector]:
        """Read Gold Parquet partitions back as FeatureVectors."""
        target_keys = list(keys) if keys is not None else self.backend.list_keys("gold/")
        out: list[FeatureVector] = []
        for key in sorted(target_keys):
            if not key.endswith(".parquet"):
                continue
            buf = pa.py_buffer(self.backend.get_bytes(key))
            table = pq.read_table(buf)
            for row in table.to_pylist():
                out.append(
                    FeatureVector(
                        incident_id=row["incident_id"],
                        h3_cell_id=row["h3_cell_id"],
                        bucket_start=datetime.fromisoformat(row["bucket_start"]),
                        values={name: float(row[name]) for name in FEATURE_NAMES},
                        label=row["label"],
                    )
                )
        return out

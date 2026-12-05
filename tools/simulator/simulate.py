"""Deterministic urban event simulator for Locus.

Produces anonymized H3 telemetry across four scenarios (baseline,
hotspot_burst, multi_type_convergence, duplicate_burst) and optionally
publishes to Kinesis (LocalStack/AWS) or HTTP ingestion, or summarizes to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

import boto3
import h3
import httpx
import numpy as np
from pydantic import BaseModel, Field

from locus.ingestion.anonymize import DEFAULT_BBOX, DEFAULT_H3_RESOLUTION
from locus.shared.schemas import AnonymizedSignal, SignalType

_SIGNAL_TYPES = tuple(SignalType)
_SOURCES = ("sim_dispatch", "sim_traffic", "sim_municipal")


class SimulatorConfig(BaseModel):
    """Configuration for deterministic urban telemetry simulation."""

    seed: int = 42
    rate_per_s: float = Field(default=100.0, gt=0.0)
    cells: int = Field(default=500, ge=1)
    spatial_dist: Literal["uniform", "hotspot"] = "uniform"
    scenario: Literal[
        "baseline",
        "hotspot_burst",
        "multi_type_convergence",
        "duplicate_burst",
    ] = "baseline"
    target: Literal["stdout", "kinesis", "http"] = "stdout"
    duration_s: int = Field(default=10, ge=1)
    endpoint_url: str = os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566")
    stream_name: str = os.environ.get("LOCUS_KINESIS_STREAM", "locus-signals")
    ingestion_url: str = os.environ.get("LOCUS_INGESTION_URL", "http://localhost:8000/v1/signals")


def _sample_h3_cells(rng: np.random.Generator, count: int) -> list[str]:
    lat_span = DEFAULT_BBOX.lat_max - DEFAULT_BBOX.lat_min
    lon_span = DEFAULT_BBOX.lon_max - DEFAULT_BBOX.lon_min
    cells: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(cells) < count and attempts < count * 20:
        attempts += 1
        lat = float(DEFAULT_BBOX.lat_min + rng.uniform(0.05, 0.95) * lat_span)
        lon = float(DEFAULT_BBOX.lon_min + rng.uniform(0.05, 0.95) * lon_span)
        cell = h3.latlng_to_cell(lat, lon, DEFAULT_H3_RESOLUTION)
        if cell not in seen:
            seen.add(cell)
            cells.append(cell)
    return cells


def generate(cfg: SimulatorConfig) -> Iterator[AnonymizedSignal]:
    """Yield a deterministic sequence of anonymized H3 telemetry signals."""
    rng = np.random.default_rng(cfg.seed)
    cell_pool = _sample_h3_cells(rng, cfg.cells)
    total_events = max(1, round(cfg.rate_per_s * cfg.duration_s))
    start = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    # Hotspot weighting concentrates 65% of volume in the first 5% of cells.
    n_hot = max(1, len(cell_pool) // 20)
    if cfg.spatial_dist == "hotspot" or cfg.scenario == "hotspot_burst":
        weights = np.array(
            [12.0 if i < n_hot else 1.0 for i in range(len(cell_pool))], dtype=np.float64
        )
    else:
        weights = np.ones(len(cell_pool), dtype=np.float64)
    probs = weights / weights.sum()

    hotspot_cell = cell_pool[0]
    duplicate_bucket_time = start + timedelta(seconds=5)

    for idx in range(total_events):
        sig_id = str(UUID(bytes=rng.bytes(16), version=4))
        step_s = idx / cfg.rate_per_s
        event_time = start + timedelta(seconds=step_s)

        if cfg.scenario == "multi_type_convergence" and idx % 5 == 0:
            cell = hotspot_cell
            sig_type = _SIGNAL_TYPES[(idx // 5) % len(_SIGNAL_TYPES)]
            magnitude = float(rng.uniform(3.0, 5.0))
        elif cfg.scenario == "duplicate_burst" and idx % 4 == 0:
            cell = hotspot_cell
            sig_type = SignalType.emergency_call
            event_time = duplicate_bucket_time
            magnitude = 4.0
        elif cfg.scenario == "hotspot_burst" and idx % 3 == 0:
            cell = hotspot_cell
            sig_type = SignalType.urban_alert
            magnitude = float(rng.uniform(3.5, 5.0))
        else:
            cell_idx = int(rng.choice(len(cell_pool), p=probs))
            cell = cell_pool[cell_idx]
            sig_type = _SIGNAL_TYPES[int(rng.integers(0, len(_SIGNAL_TYPES)))]
            magnitude = float(rng.uniform(0.5, 2.5))

        yield AnonymizedSignal(
            id=sig_id,
            h3_cell_id=cell,
            signal_type=sig_type,
            event_time=event_time,
            magnitude=round(magnitude, 4),
            source=_SOURCES[int(rng.integers(0, len(_SOURCES)))],
        )


def _publish_kinesis(cfg: SimulatorConfig, signals: list[AnonymizedSignal]) -> int:
    client = boto3.client(
        "kinesis",
        endpoint_url=cfg.endpoint_url,
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
    )
    sent = 0
    for offset in range(0, len(signals), 250):
        batch = signals[offset : offset + 250]
        records = [
            {
                "Data": sig.model_dump_json().encode("utf-8"),
                "PartitionKey": sig.h3_cell_id,
            }
            for sig in batch
        ]
        resp = client.put_records(StreamName=cfg.stream_name, Records=records)
        sent += len(batch) - int(resp.get("FailedRecordCount", 0))
    return sent


def _publish_http(cfg: SimulatorConfig, signals: list[AnonymizedSignal]) -> int:
    sent = 0
    with httpx.Client(timeout=5.0) as client:
        for sig in signals:
            resp = client.post(cfg.ingestion_url, json=sig.model_dump(mode="json"))
            if resp.status_code < 300:
                sent += 1
    return sent


def run_simulation(cfg: SimulatorConfig) -> dict[str, object]:
    """Run the configured simulation and return a compact summary dict."""
    signals = list(generate(cfg))
    type_counts = Counter(sig.signal_type.value for sig in signals)
    unique_cells = len({sig.h3_cell_id for sig in signals})

    delivered = len(signals)
    if cfg.target == "kinesis":
        delivered = _publish_kinesis(cfg, signals)
    elif cfg.target == "http":
        delivered = _publish_http(cfg, signals)

    return {
        "scenario": cfg.scenario,
        "target": cfg.target,
        "seed": cfg.seed,
        "generated": len(signals),
        "delivered": delivered,
        "unique_cells": unique_cells,
        "signal_types": dict(sorted(type_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Locus urban telemetry simulator")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=100.0)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--cells", type=int, default=500)
    parser.add_argument(
        "--spatial-dist",
        choices=("uniform", "hotspot"),
        default="uniform",
    )
    parser.add_argument(
        "--scenario",
        choices=("baseline", "hotspot_burst", "multi_type_convergence", "duplicate_burst"),
        default="baseline",
    )
    parser.add_argument("--target", choices=("stdout", "kinesis", "http"), default="stdout")
    args = parser.parse_args(argv)

    cfg = SimulatorConfig(
        seed=args.seed,
        rate_per_s=args.rate,
        duration_s=args.duration,
        cells=args.cells,
        spatial_dist=args.spatial_dist,
        scenario=args.scenario,
        target=args.target,
    )
    summary = run_simulation(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

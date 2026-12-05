"""Unit tests for the ingestion-edge anonymizer (src/locus/ingestion/anonymize.py)."""

from datetime import UTC, datetime

import h3
import pytest

from locus.ingestion.anonymize import (
    DEFAULT_BBOX,
    DEFAULT_H3_RESOLUTION,
    BoundingBox,
    InvalidSignalError,
    anonymize,
    anonymize_with_dropped,
)
from locus.shared.schemas import PRIVACY_ALLOWLIST

# Downtown Sao Paulo, inside DEFAULT_BBOX.
LAT, LON = -23.5505, -46.6333


def _raw_event(**overrides) -> dict:
    base = {
        "id": "evt-1",
        "signal_type": "emergency_call",
        "event_time": "2024-06-01T12:00:00+00:00",
        "lat": LAT,
        "lon": LON,
        "magnitude": 3.0,
        "source": "cad_gateway",
        # Non-allowlisted, PII-bearing fields that must be dropped.
        "caller_name": "Maria Silva",
        "caller_phone": "+55 11 99999-0000",
        "device_id": "IMEI-123456",
        "free_text": "There is smoke coming from the second floor.",
    }
    base.update(overrides)
    return base


class TestAllowlistProjection:
    def test_output_carries_only_allowlisted_fields(self):
        signal = anonymize(_raw_event())
        dumped = signal.model_dump()
        assert set(dumped) == set(PRIVACY_ALLOWLIST)
        for forbidden in ("caller_name", "caller_phone", "device_id", "free_text"):
            assert forbidden not in dumped

    def test_no_pii_value_leaks_into_serialized_output(self):
        signal = anonymize(_raw_event())
        text = signal.model_dump_json()
        assert "Maria" not in text
        assert "99999" not in text
        assert "IMEI" not in text
        assert "smoke" not in text
        # Raw coordinates must not survive either.
        assert str(LAT) not in text
        assert str(LON) not in text

    def test_dropped_count_counts_only_non_allowlisted_fields(self):
        signal, dropped = anonymize_with_dropped(_raw_event())
        # lat/lon/timestamp are input-only keys, never "dropped"; the four
        # PII fields are.
        assert dropped == 4
        assert signal.source == "cad_gateway"

    def test_dropped_field_names_never_include_values(self):
        names: list[str] = []
        anonymize(_raw_event(), dropped_fields=names)
        assert "caller_name" in names
        assert all("=" not in n for n in names)


class TestH3Conversion:
    def test_res9_conversion_matches_h3_reference(self):
        signal = anonymize(_raw_event())
        expected = h3.latlng_to_cell(LAT, LON, DEFAULT_H3_RESOLUTION)
        assert signal.h3_cell_id == expected
        assert h3.get_resolution(signal.h3_cell_id) == 9
        assert len(signal.h3_cell_id) == 15

    def test_custom_resolution_is_honoured(self):
        signal = anonymize(_raw_event(), h3_resolution=7)
        assert h3.get_resolution(signal.h3_cell_id) == 7

    def test_explicit_h3_cell_id_is_used_and_coords_dropped(self):
        cell = h3.latlng_to_cell(LAT, LON, 9)
        raw = _raw_event(h3_cell_id=cell)
        raw.pop("lat")
        raw.pop("lon")
        signal = anonymize(raw)
        assert signal.h3_cell_id == cell
        assert "lat" not in signal.model_dump()

    def test_same_point_maps_to_same_cell_regardless_of_extra_fields(self):
        s1 = anonymize(_raw_event())
        s2 = anonymize(_raw_event(caller_name="Someone Else"))
        assert s1.h3_cell_id == s2.h3_cell_id


class TestBboxRejection:
    @pytest.mark.parametrize(
        ("lat", "lon"),
        [
            (0.0, LON),  # lat=0 sentinel
            (LAT, 0.0),  # lon=0 sentinel
            (0.0, 0.0),  # null island
            (10.0, 10.0),  # far outside the bbox
            (-23.0, LON),  # north of the bbox
            (LAT, -46.10),  # east of the bbox
            (91.0, LON),  # outside geographic range
        ],
    )
    def test_invalid_coordinates_rejected(self, lat, lon):
        with pytest.raises(InvalidSignalError) as exc:
            anonymize(_raw_event(lat=lat, lon=lon))
        assert exc.value.reason == "invalid_coordinates"

    def test_boundary_coordinates_are_accepted(self):
        bbox = DEFAULT_BBOX
        signal = anonymize(_raw_event(lat=bbox.lat_min, lon=bbox.lon_min))
        assert h3.is_valid_cell(signal.h3_cell_id)

    def test_custom_bbox_is_applied(self):
        tight = BoundingBox(lat_min=-23.60, lat_max=-23.50, lon_min=-46.70, lon_max=-46.60)
        assert anonymize(_raw_event(), bbox=tight).h3_cell_id
        with pytest.raises(InvalidSignalError):
            # Valid for the default bbox, outside the tight one.
            anonymize(_raw_event(lat=-23.45, lon=-46.35), bbox=tight)

    def test_missing_coordinates_rejected(self):
        raw = _raw_event()
        raw.pop("lat")
        raw.pop("lon")
        with pytest.raises(InvalidSignalError, match="lat/lon or h3_cell_id"):
            anonymize(raw)


class TestSchemaViolations:
    def test_unknown_signal_type_rejected(self):
        with pytest.raises(InvalidSignalError) as exc:
            anonymize(_raw_event(signal_type="seismic"))
        assert exc.value.reason == "invalid_signal_type"

    def test_missing_event_time_rejected(self):
        raw = _raw_event()
        raw.pop("event_time")
        with pytest.raises(InvalidSignalError) as exc:
            anonymize(raw)
        assert exc.value.reason == "missing_event_time"

    def test_unparseable_event_time_rejected(self):
        with pytest.raises(InvalidSignalError) as exc:
            anonymize(_raw_event(event_time="not-a-date"))
        assert exc.value.reason == "invalid_event_time"

    def test_nan_magnitude_rejected(self):
        with pytest.raises(InvalidSignalError) as exc:
            anonymize(_raw_event(magnitude=float("nan")))
        assert exc.value.reason == "invalid_magnitude"

    def test_timestamp_alias_accepted_for_event_time(self):
        raw = _raw_event()
        raw.pop("event_time")
        raw["timestamp"] = "2024-06-01T12:00:00+00:00"
        signal = anonymize(raw)
        assert signal.event_time == datetime(2024, 6, 1, 12, 0, tzinfo=UTC)

    def test_non_mapping_payload_rejected(self):
        with pytest.raises(InvalidSignalError) as exc:
            anonymize("not-a-dict")  # type: ignore[arg-type]
        assert exc.value.reason == "invalid_payload"


class TestIdAndDefaults:
    def test_raw_id_is_preserved(self):
        assert anonymize(_raw_event(id="evt-42")).id == "evt-42"

    def test_signal_id_override_wins(self):
        assert anonymize(_raw_event(), signal_id="assigned-1").id == "assigned-1"

    def test_id_is_generated_when_absent(self):
        raw = _raw_event()
        raw.pop("id")
        assert anonymize(raw).id

    def test_defaults_applied(self):
        raw = _raw_event()
        raw.pop("magnitude")
        raw.pop("source")
        signal = anonymize(raw)
        assert signal.magnitude == 1.0
        assert signal.source == "unknown"

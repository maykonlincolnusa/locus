"""Unit tests for the shared Locus contracts (src/locus/shared/schemas.py)."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from locus.shared.schemas import (
    LEGACY_SEVERITY_ALIASES,
    PRIVACY_ALLOWLIST,
    AnonymizedSignal,
    Briefing,
    IncidentRecord,
    Severity,
    SignalType,
    WindowStats,
    resolve_severity,
)


def _signal(**overrides) -> dict:
    base = {
        "id": "sig-1",
        "h3_cell_id": "89a10b42c3fffff",
        "signal_type": "emergency_call",
        "event_time": datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC),
        "magnitude": 2.5,
        "source": "simulator",
    }
    base.update(overrides)
    return base


def _window(**overrides) -> dict:
    base = {
        "h3_cell_id": "89a10b42c3fffff",
        "window_start": datetime(2024, 6, 1, 11, 50, 0, tzinfo=UTC),
        "window_end": datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC),
        "window_seconds": 600,
        "count": 12,
        "growth_rate": 1.5,
        "entropy": 1.25,
    }
    base.update(overrides)
    return base


class TestAnonymizedSignal:
    def test_field_set_is_exactly_the_privacy_allowlist(self):
        assert set(AnonymizedSignal.model_fields) == set(PRIVACY_ALLOWLIST)

    def test_rejects_non_allowlisted_extra_fields(self):
        with pytest.raises(ValidationError):
            AnonymizedSignal(**_signal(phone="5511999999999"))

    def test_is_immutable(self):
        sig = AnonymizedSignal(**_signal())
        with pytest.raises(ValidationError):
            sig.magnitude = 9.9

    def test_rejects_bad_h3_cell_id_length(self):
        with pytest.raises(ValidationError):
            AnonymizedSignal(**_signal(h3_cell_id="abc"))

    def test_rejects_unknown_signal_type(self):
        with pytest.raises(ValidationError):
            AnonymizedSignal(**_signal(signal_type="seismic"))

    def test_serialization_carries_no_pii(self):
        sig = AnonymizedSignal(**_signal())
        dumped = sig.model_dump()
        assert set(dumped) == set(PRIVACY_ALLOWLIST)


class TestSeverity:
    @pytest.mark.parametrize(
        ("legacy", "canonical"),
        [
            ("routine", Severity.LOW),
            ("elevated", Severity.MEDIUM),
            ("critical", Severity.CRITICAL),
        ],
    )
    def test_legacy_aliases_map_to_canonical(self, legacy, canonical):
        assert LEGACY_SEVERITY_ALIASES[legacy] is canonical
        assert resolve_severity(legacy) is canonical

    @pytest.mark.parametrize("label", ["LOW", "MEDIUM", "CRITICAL"])
    def test_canonical_labels_resolve_to_themselves(self, label):
        assert resolve_severity(label) is Severity(label)

    def test_unknown_label_rejected(self):
        with pytest.raises(ValueError, match="unknown severity label"):
            resolve_severity("catastrophic")

    def test_emitted_values_are_canonical_only(self):
        emitted = [s.value for s in Severity]
        assert emitted == ["LOW", "MEDIUM", "CRITICAL"]
        assert set(LEGACY_SEVERITY_ALIASES).isdisjoint(emitted)

    def test_incident_record_serializes_canonical_severity(self):
        rec = IncidentRecord(
            incident_id="inc-1",
            h3_cell_id="89a10b42c3fffff",
            window_start=datetime(2024, 6, 1, 11, 50, tzinfo=UTC),
            window_end=datetime(2024, 6, 1, 12, 0, tzinfo=UTC),
            first_event_time=datetime(2024, 6, 1, 11, 52, tzinfo=UTC),
            last_event_time=datetime(2024, 6, 1, 11, 58, tzinfo=UTC),
            report_count=3,
            signal_mix={"emergency_call": 2, "urban_alert": 1},
            severity=resolve_severity("routine"),
        )
        dumped = rec.model_dump(mode="json")
        assert dumped["severity"] == "LOW"
        assert "routine" not in dumped["severity"]


class TestWindowStats:
    def test_accepts_valid_stats(self):
        stats = WindowStats(**_window())
        assert stats.count == 12
        assert stats.growth_rate == 1.5

    def test_rejects_inverted_window_bounds(self):
        with pytest.raises(ValidationError):
            WindowStats(
                **_window(
                    window_start=datetime(2024, 6, 1, 12, 0, tzinfo=UTC),
                    window_end=datetime(2024, 6, 1, 11, 50, tzinfo=UTC),
                )
            )

    def test_rejects_negative_growth_or_entropy(self):
        with pytest.raises(ValidationError):
            WindowStats(**_window(growth_rate=-0.1))
        with pytest.raises(ValidationError):
            WindowStats(**_window(entropy=-0.1))


class TestIncidentRecord:
    def test_rejects_unknown_signal_mix_keys(self):
        with pytest.raises(ValidationError, match="unknown signal types"):
            IncidentRecord(
                incident_id="inc-1",
                h3_cell_id="89a10b42c3fffff",
                window_start=datetime(2024, 6, 1, 11, 50, tzinfo=UTC),
                window_end=datetime(2024, 6, 1, 12, 0, tzinfo=UTC),
                first_event_time=datetime(2024, 6, 1, 11, 52, tzinfo=UTC),
                last_event_time=datetime(2024, 6, 1, 11, 58, tzinfo=UTC),
                report_count=1,
                signal_mix={"volcano": 1},
                severity=Severity.MEDIUM,
            )

    def test_report_count_must_be_positive(self):
        kwargs = dict(
            incident_id="inc-1",
            h3_cell_id="89a10b42c3fffff",
            window_start=datetime(2024, 6, 1, 11, 50, tzinfo=UTC),
            window_end=datetime(2024, 6, 1, 12, 0, tzinfo=UTC),
            first_event_time=datetime(2024, 6, 1, 11, 52, tzinfo=UTC),
            last_event_time=datetime(2024, 6, 1, 11, 58, tzinfo=UTC),
            report_count=0,
            signal_mix={"emergency_call": 1},
            severity=Severity.MEDIUM,
        )
        with pytest.raises(ValidationError):
            IncidentRecord(**kwargs)


class TestBriefing:
    def _briefing(self, **overrides) -> dict:
        base = {
            "incident_id": "inc-1",
            "h3_cell_id": "89a10b42c3fffff",
            "window_stats": _window(),
            "signal_mix": {"emergency_call": 4, "urban_alert": 1},
            "model_scores": {"stage1_confidence": 0.97, "reconstruction_error": 0.42},
            "summary_lines": [
                "line 1: incident summary",
                "line 2: window statistics",
                "line 3: signal mix",
                "line 4: model scores",
                "line 5: recommended review",
            ],
            "generated_by": "deterministic_fallback",
        }
        base.update(overrides)
        return base

    def test_requires_exactly_five_summary_lines(self):
        four = self._briefing()["summary_lines"][:4]
        with pytest.raises(ValidationError):
            Briefing(**self._briefing(summary_lines=four))
        briefing = Briefing(**self._briefing())
        assert len(briefing.summary_lines) == 5

    def test_decision_required_by_human_defaults_true(self):
        assert Briefing(**self._briefing()).decision_required_by_human is True

    def test_decision_marker_cannot_be_unset(self):
        with pytest.raises(ValidationError, match="human"):
            Briefing(**self._briefing(decision_required_by_human=False))

    def test_rejects_unknown_generator(self):
        with pytest.raises(ValidationError):
            Briefing(**self._briefing(generated_by="chatgpt"))

    def test_structured_fields_round_trip(self):
        briefing = Briefing(**self._briefing())
        parsed = Briefing.model_validate(briefing.model_dump(mode="json"))
        assert parsed == briefing
        assert parsed.incident_id == "inc-1"


class TestSignalType:
    def test_closed_enum(self):
        assert {t.value for t in SignalType} == {
            "emergency_call",
            "traffic_sensor",
            "urban_alert",
        }

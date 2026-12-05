"""Scaffold smoke test: the locus package is importable and versioned."""

import locus


def test_locus_importable() -> None:
    assert locus.__version__


def test_locus_subpackages_importable() -> None:
    import locus.briefing
    import locus.data_pipeline
    import locus.ingestion
    import locus.ml
    import locus.shared
    import locus.triage

    assert all(
        mod is not None
        for mod in (
            locus.shared,
            locus.ingestion,
            locus.triage,
            locus.briefing,
            locus.data_pipeline,
            locus.ml,
        )
    )

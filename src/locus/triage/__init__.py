"""Triage ML service: consumes Signals, maintains per-H3-cell sliding-window
statistics, deduplicates, runs the two-stage ML pipeline, and classifies
incident severity."""

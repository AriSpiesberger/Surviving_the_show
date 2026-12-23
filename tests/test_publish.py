"""Tests for evals.publish: finished reports are copied without local paths."""
from __future__ import annotations

import json

import pytest

from evals.publish import publish
from prospects import config


def test_publish_copies_report_and_strips_local_paths(tmp_path):
    src = tmp_path / "evaluation"
    src.mkdir()
    (src / "per_horizon.csv").write_text("a\n1\n")
    (src / "README.md").write_text("# report\n")
    (src / "scratch.pkl").write_text("not published")
    model = str(config.REPO_ROOT / "runs" / "current" / "models" / "v3.pkl")
    (src / "headline.json").write_text(json.dumps({"model": model, "weighted_ap": 0.5}))

    publish(src, "v9", tmp_path / "results")

    out = tmp_path / "results" / "v9"
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "headline.json", "per_horizon.csv"]
    assert json.loads((out / "headline.json").read_text()) == {
        "model": "runs/current/models/v3.pkl", "weighted_ap": 0.5}


def test_publish_refuses_an_unfinished_report(tmp_path):
    with pytest.raises(FileNotFoundError):
        publish(tmp_path, "v9", tmp_path / "results")

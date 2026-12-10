import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Polygon

from service.batch_diagnostics import BatchDiagnostics
from service.fusion import _validated_geometry, reconcile
from tools.replay_batch_diagnostics import replay_group


@pytest.mark.parametrize("group, count", [(6, 1), (8, 1), (23, 1), (33, 1), (39, 2),
                                         (13, 1), (48, 2), (17, 1), (41, 1), (49, 1), (50, 1)])
def test_saved_geometry_group(group, count):
    fixture = Path(__file__).with_name("data") / "batch_99c06683_regression.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    case = data["cases"][str(group)]
    tiles = {tid: SimpleNamespace(**bounds) for tid, bounds in data["tiles"].items()}
    args = data["session_id"], data["image"], tiles
    actual = replay_group(*args, case["members"], case["neighbors"], case["attempts"])
    assert actual == replay_group(*args, case["members"][::-1], case["neighbors"], case["attempts"])
    polygons, diagnostics = actual
    assert len(polygons) == count
    assert {src for p in polygons for src in p["original_polygon_ids"]} == {
        src for p in case["members"] for src in p["original_polygon_ids"]}
    if group == 13:
        p, = polygons
        assert p["fusion_method"] == "complete_fragment_selection"
        full = max(case["members"], key=lambda item: Polygon(item["points"]).area)
        assert Polygon(p["points"]).equals(Polygon(full["points"]))
    else:
        assert all(p["review_status"] == "pending_review" for p in polygons)
    if group in {17, 41, 49, 50}:
            expected = ("near_image_boundary_unverified" if group == 17
                        else "original_image_boundary_evidence")
            assert any(d["reason"] == expected for d in diagnostics)


def test_only_redundant_vertices_are_normalized():
    points = [[1, 1], [1, 1], [6, 1], [6, 6], [1, 6], [1, 1]]
    cleaned, geometry, evidence = _validated_geometry(points)
    assert cleaned == [[1, 1], [6, 1], [6, 6], [1, 6]]
    assert geometry.area == 25 and evidence["removed_vertices"] == 2
    bow = [[1, 1], [6, 6], [1, 6], [6, 1]]
    cleaned, geometry, evidence = _validated_geometry(bow)
    assert cleaned == bow and not geometry.is_valid and evidence is None


def test_invalid_source_and_original_points_are_captured(tmp_path):
    audit = BatchDiagnostics(tmp_path, "sample", 4096)
    bad = SimpleNamespace(id="roof", score=.9, score_cls=.9,
                          points=[[1, 1], [6, 6], [1, 6], [6, 1]])
    tile = SimpleNamespace(x=10, y=0, width=20, height=20)
    result, diagnostics = reconcile("sample", 30, 20, {"t": tile}, {"t": [bad]},
                                    lambda roi: [], audit)
    assert not result and diagnostics[0]["sources"] == ["t/roof"]
    entry = json.loads(audit.path.read_text())
    assert entry["source"] == "t/roof" and entry["score"] == .9
    assert entry["points"] == [[11, 1], [16, 6], [11, 6], [16, 1]]
    assert entry["coordinate_space"] == "original_image_pixel"
    assert "Self-intersection" in entry["reason"]


def test_diagnostics_budget_and_late_events(tmp_path):
    audit = BatchDiagnostics(tmp_path, "limit", 256)
    audit("first")
    audit("too_large", points=[0] * 1024)
    audit("late")
    assert audit.path.stat().st_size <= 256
    assert [json.loads(line)["event"] for line in audit.path.read_text().splitlines()] == [
        "first", "capacity_reached"]

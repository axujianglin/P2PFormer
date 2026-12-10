"""Replay real final-snapshot geometry with simulated ROI failures."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, Polygon

from service.fusion import _cut_trace, reconcile_evidence as reconcile


@pytest.mark.parametrize("points", [
    [(0, .05), (4, .49), (4, 5), (0, 5)],  # Steep near-edge segments.
    [(0, .6), (10, .6), (10, 5), (0, 5)],  # Outside the subpixel band.
    [(0, 0), (5, 3), (10, 0), (10, 5), (0, 5)],  # Point contacts.
])
def test_weak_edge_contact_does_not_produce_cut_trace(points):
    assert _cut_trace(Polygon(points), 1, 0, LineString([(0, 0), (10, 0)])) is None


@pytest.mark.parametrize("label, expected", [
    ("screenshot", "r00001_c00000/building_0009"),
    ("north", "r00000_c00000/building_0013"),
    ("holdout", "r00002_c00004/building_0033"),
    ("insufficient", None),
    ("both_clipped", None),
])
def test_real_subpixel_cases(label, expected):
    fixture = Path(__file__).with_name("data") / "batch_subpixel_cut_regression.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    case = data["cases"][label]
    tiles = {tid: SimpleNamespace(**tile) for tid, tile in data["tiles"].items()}
    results = {}
    neighbor = case["neighbor"]
    # A fused neighbor's raw detections were not saved. Use its visible
    # geometry as one independent competing footprint in this replay.
    for record in case["pair"] + [neighbor]:
        sources = record["original_polygon_ids"]
        tid, pid = sources[0].split("/")
        tile = tiles[tid]
        results.setdefault(tid, []).append(SimpleNamespace(
            id=pid, score=record["score"], score_cls=record["score_cls"],
            points=[[x - tile.x, y - tile.y] for x, y in record["points"]]))
    sources = sorted(p["original_polygon_ids"][0] for p in case["pair"])

    def run(inputs):
        attempts = {tuple(a["roi"]): a for a in case["attempts"]}

        def infer(roi):
            attempt = attempts.get(roi, {})
            return [SimpleNamespace(points=points, score=.9, score_cls=.9)
                    for reason, points in (
                        ("invalid_geometry", [[1, 1], [2, 1], [3, 1]]),
                        ("insufficient_source_coverage", [[1, 1], [3, 1], [3, 3]]),
                    ) if reason in attempt.get("rejected", [])]

        return reconcile(data["session_id"], **data["image"], tiles=tiles,
                         results=inputs, reinfer=infer)

    output, diagnostics = run(results)
    assert (output, diagnostics) == run({
        tid: list(reversed(results[tid])) for tid in reversed(results)})
    assert any(p["original_polygon_ids"] == neighbor["original_polygon_ids"][:1]
               and p["points"] == neighbor["points"] for p in output)
    target = [p for p in output if set(p["original_polygon_ids"]).intersection(sources)]
    if expected is None:
        assert len(target) == (1 if label == "both_clipped" else 2)
        assert all(p["review_status"] == "pending_review" for p in target)
        if label == "both_clipped":
            assert target[0]["original_polygon_ids"] == sources
        return
    survivor, = target
    method = "complete_fragment_selection" if label in {"north", "holdout"} else "cut_edge_quality_selection"
    assert survivor["fusion_method"] == method
    assert survivor["original_polygon_ids"] == sources
    assert survivor["tile_ids"] == sorted(src.split("/")[0] for src in sources)
    from shapely.geometry import Polygon
    assert Polygon(survivor["points"]).equals(Polygon(next(
        p["points"] for p in case["pair"] if p["original_polygon_ids"] == [expected])))
    audit = next(d for d in diagnostics if d["reason"] == method)
    if method == "cut_edge_quality_selection":
        assert audit["attempts"] == case["attempts"]
    else:
        assert audit["evidence"][0]["kind"] == "visible_fragment"

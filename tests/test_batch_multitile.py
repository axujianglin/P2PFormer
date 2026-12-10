"""Replay three- and four-source groups from the latest batch snapshot."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from service.fusion import reconcile_evidence as reconcile, stable_id


@pytest.mark.parametrize("index, competing", [(0, False), (0, True), (1, False)])
def test_real_multitile_group(index, competing):
    fixture = Path(__file__).with_name("data") / "batch_multitile_regression.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    tiles = {tid: SimpleNamespace(**bounds) for tid, bounds in data["tiles"].items()}
    case = data["cases"][index]
    results = {}
    for p in case["polygons"]:
        tid, pid = p["source"].split("/")
        t = tiles[tid]
        results.setdefault(tid, []).append(SimpleNamespace(
            id=pid, score=p["score"], score_cls=p["score_cls"],
            points=[[x-t.x, y-t.y] for x, y in p["points"]]))

    if competing:
        tid = case["keeper"].split("/")[0]
        t = tiles[tid]
        # Independent nearby footprint, within the external-candidate guard.
        results[tid].append(SimpleNamespace(
            id="neighbor", score=.9, score_cls=.9,
            points=[[x-t.x, y-t.y] for x, y in
                    [(8138, 1940), (8153, 1940), (8153, 1950), (8138, 1950)]]))

    def infer(roi):
        rejections = next((a.get("rejected", []) for a in case["attempts"]
                           if a["roi"] == list(roi)), [])
        return [SimpleNamespace(points=points, score=.9, score_cls=.9)
                for reason, points in (
                    ("invalid_geometry", [[1, 1], [2, 1], [3, 1]]),
                    ("insufficient_source_coverage", [[1, 1], [3, 1], [3, 3]]),
                ) if reason in rejections]

    def run(inputs):
        return reconcile(data["session_id"], **data["image"],
                         tiles=tiles, results=inputs, reinfer=infer)

    output, diagnostics = run(results)
    assert (output, diagnostics) == run({
        tid: list(reversed(results[tid])) for tid in reversed(results)})
    sources = sorted(p["source"] for p in case["polygons"])
    target = [p for p in output if set(p["original_polygon_ids"]).intersection(sources)]
    if not case["keeper"] or competing:
        assert len(target) == (len(sources) if competing else 1)
        assert all(p["review_status"] == "pending_review" for p in target)
        if not competing:
            assert target[0]["original_polygon_ids"] == sources
        if competing:
            assert any(p["original_polygon_ids"] == [tid + "/neighbor"] for p in output)
        return
    polygon, = target
    assert polygon["id"] == stable_id(data["session_id"], sources)
    assert polygon["original_polygon_ids"] == sources
    assert polygon["tile_ids"] == sorted(src.split("/")[0] for src in sources)
    assert polygon["points"] == next(p["points"] for p in case["polygons"]
                                     if p["source"] == case["keeper"])
    assert polygon["fusion_method"] == "cut_edge_quality_selection"
    audit = next(d for d in diagnostics if d['reason'] == 'cut_edge_quality_selection')
    assert audit["attempts"] == case["attempts"]
    assert len(audit["evidence"]["fragments"]) == 2
    assert all(e["orthogonal_support"] for e in audit["evidence"]["fragments"])

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Polygon

from service.fusion import _has_outer_cut, reconcile_evidence as reconcile


@pytest.fixture
def cases():
    return json.loads(Path(__file__).with_name("data").joinpath(
        "batch_boundary_regression.json").read_text(encoding="utf-8"))


def record(p, tile, origin=None):
    x, y = origin or (tile.x, tile.y)
    return SimpleNamespace(id=p["original_polygon_ids"][0].split("/")[1],
                           points=[[a-x, b-y] for a, b in p["points"]],
                           score=.9, score_cls=.9)


def test_saved_boundary_contact_and_cut_have_different_outcomes(cases):
    tile = SimpleNamespace(x=0, y=0, width=1024, height=1024)
    for case in (c for c in cases if len(c["after"]) == 1):
        p = case["after"][0]
        cut = p["original_polygon_ids"] == ["r00000_c00000/building_0002"]
        assert Polygon(p["points"]).distance(Polygon.from_bounds(0, 0, 10088, 2672).boundary) <= .5
        assert _has_outer_cut(Polygon(p["points"]), 10088, 2672) == cut
        calls = []
        polygons, _ = reconcile("regression", 10088, 2672, {"r00000_c00000": tile},
                                {"r00000_c00000": [record(p, tile)]},
                                lambda roi: calls.append(roi) or [])
        result, = polygons
        assert not calls
        assert result["points"] == p["points"]
        assert result["review_status"] == ("pending_review" if cut else "confirmed")


def test_unique_valid_roi_replaces_boundary_fragments_atomically(cases):
    case = next(c for c in cases if len(c["after"]) == 2)
    tiles = {"r00000_c00008": SimpleNamespace(x=7168, y=0, width=1024, height=1024),
             "r00000_c00009": SimpleNamespace(x=8064, y=0, width=1024, height=1024)}
    inputs = {}
    for p in case["after"]:
        tid = p["original_polygon_ids"][0].split("/")[0]
        inputs[tid] = [record(p, tiles[tid])]
    # Historical raw ROI candidates are absent. Simulate a validated
    # in-image extent on these real fragments to exercise publication.
    roof = Polygon(case["after"][0]["points"]).union(
        Polygon(case["after"][1]["points"])).convex_hull
    points = list(roof.exterior.coords)[:-1]
    polygons, diagnostics = reconcile(
        "regression", 10088, 2672, tiles, inputs,
        lambda roi: [SimpleNamespace(points=[[x-roi[0], y-roi[1]] for x, y in points],
                                     score=.9, score_cls=.9)])
    result, = polygons
    assert result["fusion_method"] == "original_roi_reinference"
    assert result["review_status"] == "pending_review"
    assert result["original_polygon_ids"] == sorted(
        p["original_polygon_ids"][0] for p in case["after"])
    assert any(d["reason"] == "roi_restored_visible_extent" for d in diagnostics)

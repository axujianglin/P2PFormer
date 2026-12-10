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
    assert entry["reason"] == "invalid_geometry" and entry["action"] == "filter"
    assert "Self-intersection[13.5 3.5]" == entry["validity"]
    assert entry["original_bbox_xyxy"] == [11, 1, 16, 6]
    assert entry["zero_area"] and entry["distinct_vertices"] == 4


def test_diagnostics_budget_and_late_events(tmp_path):
    audit = BatchDiagnostics(tmp_path, "limit", 256)
    audit("first")
    audit("too_large", points=[0] * 1024)
    audit("late")
    assert audit.path.stat().st_size <= 256
    assert [json.loads(line)["event"] for line in audit.path.read_text().splitlines()] == [
        "first", "capacity_reached"]


def test_post_nms_indices_map_to_assigned_ids_without_extra_inference(monkeypatch):
    import sys
    from types import ModuleType
    import numpy as np
    from service.app import _build_polygons
    from service.predictor import P2PFormerPredictor
    from tools.query_batch_diagnostics import query

    class Tensor:
        def __init__(self, rows):
            self.rows = np.asarray(rows)

        def __len__(self):
            return len(self.rows)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.rows

    calls = []
    contours = [[[2, 2], [8, 2], [8, 8]], [[5, 5], [8, 5], [5, 8]],
                [[float("nan"), 4], [8, 5], [5, 8]], [[1, 1], [8, 200], [5, 8]],
                [[4, 4], [4, 4], [4, 4]], [[8, 8], [10, 8], [8, 10]]]

    def infer(model, image):
        calls.append(image.shape)
        boxes = Tensor([[0, 0, 10, 10, s] for s in [.1, .8, .9, .8, .9, float("nan")]])
        model.convert_contour2mask([contours], [[0]*6], [boxes],
                                   [dict(img_shape=(10, 10, 3), scale_factor=[.5]*4)])

    api = ModuleType("mmdet.apis")
    api.inference_detector = infer
    monkeypatch.setitem(sys.modules, "mmdet.apis", api)
    predictor = P2PFormerPredictor(None)
    predictor.model = SimpleNamespace(bbox_head=SimpleNamespace(
        num_classes=1, test_cfg=dict(score_thr=.027, nms=dict(type="nms", iou_threshold=.62), max_per_img=100)),
        line_head=SimpleNamespace(expand_scale=1.))
    events = []

    def audit(event, **fields):
        events.append(dict(event=event, tile_id="t", **fields))
        if event == "input_polygon":
            events[-1]["source"] = "t/" + fields["polygon_id"]

    pixels = np.zeros((20, 20, 3))
    baseline = _build_polygons(predictor.infer(pixels, .5), 20, 20, "P2PFormer")
    traced = _build_polygons(predictor.infer(pixels, .5, audit=audit), 20, 20, "P2PFormer", audit=audit)
    assert traced == baseline and len(calls) == 2
    assert events[0]["model_test_cfg"]["score_thr"] == .027 and events[0]["count"] == 6
    assert {e["model_index"]:e["reason"] for e in events if e["event"] == "model_contour"} == {
        0:"below_threshold", 1:"restored", 2:"non_finite_points", 3:"outside_restore_tolerance",
        4:"fewer_than_three_distinct_points", 5:"invalid_score"}
    assert next(e for e in events if e.get("model_index") == 3)["tolerance_xy"] == [1., 1.]
    assert events[-1]["polygon_id"] == "building_0001" and events[-1]["model_index"] == 1
    assert {e["event"] for e in query(events, source="t/building_0001")} >= {"model_contour", "input_polygon"}


def test_replacement_and_roi_validation_summary_and_spatial_lookup():
    from tools.query_batch_diagnostics import query

    def shape(i, x0, x1):
        return SimpleNamespace(id=i, points=[[x0, 20], [x1, 20], [x1, 50], [x0, 50]],
                               score=.9, score_cls=.9)

    t = SimpleNamespace(x=0, y=0, width=80, height=100)
    predictions = {"t": [shape("whole", 15, 33), shape("dup", 16, 29), shape("fragment", 60, 80)]}
    events = []
    calls = []

    def infer(roi, sources=None):
        calls.append(roi)
        return [] if len(calls) != 2 else [shape("unrelated", 1, 4)]

    def audit(event, **fields):
        events.append(dict(event=event, **fields))

    original = reconcile("s", 200, 100, {"t": t}, predictions, infer)
    count = len(calls)
    calls.clear()
    assert reconcile("s", 200, 100, {"t": t}, predictions, infer, audit) == original
    assert len(calls) == count
    stable = next(e for e in events if e["event"] == "overlap_component" and len(e["sources"]) == 2)
    assert stable["replaced_sources"] == ["t/dup"] and stable["retained_source"] == "t/whole"
    selected = query(events, area=[70, 25, 70, 25])
    assert any(e["event"] == "roi_prediction" and e["reason"] == "insufficient_fragment_coverage"
               for e in selected)
    assert [a["reason"] for e in selected if e["event"] == "roi_attempts" for a in e["attempts"]] == [
        "zero_predictions", "validation_rejected", "zero_predictions"]


def test_query_cli_finds_unpublished_geometry_and_draws_overlay(tmp_path, monkeypatch):
    import sys
    from PIL import Image
    from tools.query_batch_diagnostics import main

    audit = BatchDiagnostics(tmp_path, "s", 4096)
    audit("batch_manifest", manifest=dict(session_id="s"), diagnostics_version=2)
    audit("tile_geometry", tile_id="t", source="t/roof", points=[[8, 8], [16, 16], [8, 16], [16, 8]],
          original_bbox_xyxy=[8, 8, 16, 16], action="filter", reason="invalid_geometry",
          validity="Self-intersection[12 12]")
    audit("overflow", example="x"*5000)
    assert audit.path.stat().st_size <= 4096
    image = tmp_path / "image.png"
    Image.new("RGB", (32, 32)).save(image)
    output, overlay = tmp_path / "query.json", tmp_path / "overlay.png"
    monkeypatch.setattr(sys, "argv", ["query_batch_diagnostics", str(tmp_path), "--session", "s",
                                    "--point", "12", "12", "--image", str(image),
                                    "--overlay", str(overlay), "--output", str(output)])
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert "audit_truncated" in result["limitations"] and "final_audit_missing" in result["limitations"]
    record, = result["events"]
    assert record["source"] == "t/roof" and record["validity"] == "Self-intersection[12 12]"
    assert overlay.is_file()

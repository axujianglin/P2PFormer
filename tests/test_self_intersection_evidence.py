import hashlib
import json
import zipfile
from types import SimpleNamespace

import pytest
from PIL import Image

from tools import collect_self_intersection_evidence as tool


BOW = [[4, 4], [13, 13], [4, 13], [13, 4]]
BOX = [[4, 4], [13, 4], [13, 13], [4, 13]]
SOURCE = "t/building_0038"


def event(kind, **fields):
    return dict(event=kind, session_id="batch", **fields)


def test_geometry_reports_segments_without_counting_ring_closure():
    crossing = tool.geometry(BOW+[BOW[0]])
    assert crossing["explicitly_closed"] and crossing["distinct_vertices"] == 4
    assert crossing["intersections"] == [{
        "segments": [0, 2], "kind": "crossing",
        "intersection": {"type": "Point", "coordinates": (8.5, 8.5)}}]
    assert tool.geometry(BOX)["intersections"] == []
    bad = tool.geometry([[0, 1], [float("inf"), 2], [None, 4]])
    assert bad["nonfinite_or_malformed_indices"] == [1, 2] and bad["geometry_error"]
    assert tool.geometry([[1, 2]])["is_valid"] is None


@pytest.fixture
def materials(tmp_path):
    original = tmp_path/"original.png"
    Image.new("RGB", (32, 24), "red").save(original)
    manifest = dict(session_id="batch", width=32, height=24, score_threshold=.5,
                    tiles=[dict(tile_id="t", x=0, y=0, width=25, height=24)])
    manifest_path = tmp_path/"manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    audit = tmp_path/"batch-123.jsonl"
    events = [
        event("batch_manifest", manifest=manifest, diagnostics_version=3, fusion_build="recorded-build",
              original_upload_sha256=tool.digest(original), api_key="do-not-export"),
        event("model_contour", tile_id="t", model_index=0, points=BOX, model_size=[25,24]),
        event("model_contour", tile_id="t", model_index=7, points=BOX, model_size=[25,24],
              after_inverse_flip=BOX, after_inverse_resize=BOX, after_clipping=BOW),
        event("input_polygon", source=SOURCE, tile_id="t", polygon_id="building_0038",
              model_index=7, points=BOW, tile_extent=[0,0,25,24]),
        event("tile_geometry", source=SOURCE, tile_id="t", polygon_id="building_0038",
              points=BOW, validity="Self-intersection[8.5 8.5]", original_bbox_xyxy=[4,4,13,13]),
        event("tile_geometry", source="t/building_0099", tile_id="t", points=[[None,4],[1,2],[3,4]],
              original_bbox_xyxy=[1,2,3,4]),
        event("roi_attempts", sources=[SOURCE], attempts=[{"roi":[0,0,21,21]}, {"roi":[0,0,23,23]}]),
        event("roi_prediction", roi=[0,0,21,21], roi_round=1, sources=[SOURCE], polygon_id="building_0038", points=BOX),
        event("roi_prediction", roi=[0,0,23,23], roi_round=2, sources=[SOURCE], polygon_id="building_0038", points=BOW),
        event("capacity_reached"),
    ]
    audit.write_text("".join(json.dumps(e)+"\n" for e in events))
    args = SimpleNamespace(session_id="batch", original=original, manifest=manifest_path, runtime_log=None,
                           output=tmp_path/"export", source=[SOURCE,"t/building_0099"], result=None,
                           crop_only=False)
    return args, audit


def test_hashed_zip_and_continuous_stage_evidence(materials):
    args, audit = materials
    snapshot = hashlib.sha256(audit.read_bytes()).digest()
    archive = tool.collect(args, audit)
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        prefix = archive.stem+"/"
        case = json.loads(bundle.read(prefix+"case_manifest.json"))
        assert case["original_image"]["submitted_hash_match"]
        for listing in case["files"]:
            assert hashlib.sha256(bundle.read(prefix+listing["path"])).hexdigest() == listing["sha256"]
        assert bundle.read(prefix+"images/original.png") == args.original.read_bytes()
        report = bundle.read(prefix+"report.txt").decode()
        assert "连续可观察链的 C_clipping" in report and "容量上限" in report
        assert "更上游" not in report or "模型内部 ROI" in report
        stages = json.loads(bundle.read(prefix+"stages.json"))
        assert not any(s["model_index"] == 0 for s in stages)
        assert [s["roi_round"] for s in stages if s["stage"] == "E_original_image" and s["roi"]] == [1,2]
        assert all(s["relation"] == "roi_context_identity_unverified" for s in stages if s["roi"])
        assert b"do-not-export" not in bundle.read(prefix+"events.jsonl")
    assert hashlib.sha256(audit.read_bytes()).digest() == snapshot
    args.crop_only = True
    second = tool.collect(args, audit)
    assert second != archive
    with zipfile.ZipFile(second) as bundle:
        assert not any(name.endswith("images/original.png") for name in bundle.namelist())


def test_selection_rejects_mixed_sessions_and_listing_searches_original_pixel(materials, tmp_path, monkeypatch):
    args, audit = materials
    assert tool.audit_path(audit.parent, "batch") == audit
    rows, markers = tool.list_cases(audit, "batch", "t", [8,8,8,8])
    assert [e["source"] for e in rows] == [SOURCE] and "capacity_reached" in markers
    assert tool.list_cases(audit, "batch", "t", [22,22,22,22])[0] == []
    with pytest.raises(ValueError, match="Invalid session"):
        tool.default_output("../other")
    path = tool.default_output("batch")
    monkeypatch.chdir(tmp_path)
    assert tool.default_output("batch") == path
    audit.write_text(audit.read_text()+json.dumps(dict(event="batch_final",session_id="other"))+"\n")
    with pytest.raises(ValueError, match="session mismatch"):
        tool.collect(args, audit)


def test_historical_gap_reports_first_observation_not_root_cause(materials):
    args, audit = materials
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    rows = [e for e in rows if e["event"] not in {"model_contour", "input_polygon"}]
    audit.write_text("".join(json.dumps(e)+"\n" for e in rows))
    archive = tool.collect(args, audit)
    report = archive.with_suffix("").joinpath("report.txt").read_text(encoding="utf-8")
    assert "最早已记录的自交阶段为 E_original_image，更上游未知" in report


def test_supplied_final_result_is_linked_without_modifying_inputs(materials, tmp_path):
    args, audit = materials
    args.result = tmp_path / "result.json"
    snapshot = json.dumps(dict(session_id="batch", final=True, image=dict(width=32,height=24),
        polygons=[dict(id="final-id", original_polygon_ids=[SOURCE], points=BOX,
                       fusion_method="duplicate_selection")]))
    args.result.write_text(snapshot, encoding="utf-8")
    args.runtime_log = tmp_path / "service-runtime.log"
    args.runtime_log.write_text(
        "Service configuration fusion_build=test policy=x password=never-copy\n"
        "Batch finalized session='batch' fusion_version=2 status=succeeded tiles=1/1 "
        "final_polygons=1 pending_review=0 private=never-copy\n", encoding="utf-8")
    archive = tool.collect(args, audit)
    with zipfile.ZipFile(archive) as bundle:
        prefix = archive.stem+"/"
        stages = json.loads(bundle.read(prefix+"stages.json"))
        final, = [stage for stage in stages if stage["stage"] == "G_publication"]
        assert final["polygon_id"] == "final-id" and final["relation"] == "provided_final_result"
        assert b"never-copy" not in bundle.read(prefix+"runtime_excerpt.txt")
    assert args.result.read_text(encoding="utf-8") == snapshot
    args.result.write_text(snapshot.replace('"batch"', '"other"'), encoding="utf-8")
    with pytest.raises(ValueError, match="same session"):
        tool.collect(args, audit)

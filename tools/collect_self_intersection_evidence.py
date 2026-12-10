"""Export recorded contour stages without loading or running the model."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version

from tools.query_batch_diagnostics import draw_overlay


ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,128}")
SOURCE = re.compile(r"[A-Za-z0-9_-]{1,128}/[A-Za-z0-9_-]{1,128}")
SECRET = re.compile(r"api.?key|token|password|secret|authorization|cookie|environment", re.I)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if not SECRET.search(key)}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def default_output(session):
    if not IDENTIFIER.fullmatch(session):
        raise ValueError("Invalid session ID")
    return ROOT / "diagnostics" / "self_intersection" / session


def audit_path(path, session):
    if path.is_dir():
        candidates = sorted(path.glob(f"{session}-*.jsonl"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one audit for {session}, found {len(candidates)}. Supply the exact file.")
        return candidates[0]
    return path


def audit_events(path, session):
    verified = False
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except ValueError:
                yield dict(event="unreadable_audit_line", line=number)
                continue
            if not isinstance(event, dict) or "event" not in event:
                yield dict(event="unreadable_audit_line", line=number)
                continue
            ids = [sid for sid in (event.get("session_id"), (event.get("manifest") or {}).get("session_id"))
                   if sid is not None]
            if any(sid != session for sid in ids):
                raise ValueError(f"Audit session mismatch at line {number}")
            verified |= bool(ids)
            yield event
    if not verified:
        raise ValueError("Audit has no recorded session ID")


def context(e):
    return (e.get("tile_id"), tuple(e.get("roi") or []), e.get("roi_round"),
            tuple(sorted(e.get("sources") or [])) if e.get("roi") else ())


def refs(e):
    return set(e.get("sources") or []) | ({e["source"]} if e.get("source") else set())


def overlaps(a, b):
    return bool(a and b and len(a) == len(b) == 4 and
                all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*a, *b))
                and a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3])


def list_cases(path, session, tile, area):
    rows = []
    markers = set()
    for e in audit_events(path, session):
        markers.add(e["event"])
        validity = e.get("raw_validity") or e.get("validity") or e.get("geometry_validity") or ""
        if ("self-intersection" not in validity.lower() or (tile and e.get("tile_id") != tile)
                or (area and not overlaps(e.get("original_bbox_xyxy"), area))):
            continue
        rows.append({**{k: e.get(k) for k in ("source", "sources", "tile_id", "model_index", "polygon_id",
                                              "stage", "roi", "roi_round", "score", "original_bbox_xyxy")},
                     "validity": validity})
    return rows, markers


def collect_events(path, session, selected, result):
    """First find publication relationships and bounds, then stream only matching evidence."""
    selected = set(selected)
    related = set(selected)
    if result:
        for p in result.get("polygons", []):
            sources = set(p.get("original_polygon_ids", []))
            if sources & selected:
                related.update(sources)
    bounds = []
    markers = set()
    header = {}
    publication_groups = []
    for e in audit_events(path, session):
        kind = e["event"]
        if kind == "batch_manifest":
            header = e
        if kind == "publication":
            publication_groups.append(refs(e))
        if kind == "tile_geometry" and refs(e) & selected and e.get("original_bbox_xyxy"):
            bounds.append(e["original_bbox_xyxy"])
        markers.add(kind)
    for group in publication_groups:
        if group & selected:
            related.update(group)
    area = ([min(b[0] for b in bounds)-32, min(b[1] for b in bounds)-32,
             max(b[2] for b in bounds)+32, max(b[3] for b in bounds)+32] if bounds else None)
    candidates = []
    tiles = {s.split("/")[0] for s in related}
    for e in audit_events(path, session):
        if (refs(e) & related or e.get("tile_id") in tiles or
                overlaps(e.get("original_bbox_xyxy"), area) or
                e["event"] in {"batch_manifest", "batch_final", "capacity_reached", "unreadable_audit_line"}):
            candidates.append(e)
    matched_indices = {(context(e), e["model_index"]): e["source"] for e in candidates
                       if e.get("source") in related and e.get("model_index") is not None}
    selected_events = []
    relations = []
    for e in candidates:
        if e.get("roi") and refs(e) & related:
            relation = "roi_context_identity_unverified"
        elif refs(e) & selected or matched_indices.get((context(e), e.get("model_index"))) in selected:
            relation = "selected_source"
        elif (context(e), e.get("model_index")) in matched_indices:
            relation = "published_related_source"
        elif refs(e) & related:
            relation = "published_related_source"
        elif e["event"] in {"batch_manifest", "batch_final", "capacity_reached", "unreadable_audit_line"}:
            relation = "batch_record"
        elif e["event"] in {"inference_input", "inference_output", "detector_observation", "tile_failure"}:
            relation = "inference_context"
        elif overlaps(e.get("original_bbox_xyxy"), area) and (e.get("source") or e["event"] == "model_contour"):
            relation = "nearby_candidate_identity_unverified"
        else:
            continue
        selected_events.append(e)
        relations.append(relation)
    return header, markers, area, related, selected_events, relations


def finite_point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in p)


def geometry(points):
    from shapely.geometry import LineString, Polygon
    from shapely.strtree import STRtree
    from shapely.validation import explain_validity

    finite = [tuple(p) for p in points if finite_point(p)]
    info = dict(point_count=len(points), distinct_vertices=len(set(finite)),
                nonfinite_or_malformed_indices=[i for i, p in enumerate(points) if not finite_point(p)],
                duplicate_vertex_count=len(finite)-len(set(finite)),
                explicitly_closed=bool(len(finite) > 1 and points[0] == points[-1]),
                area=None, bbox_xyxy=None, is_valid=None, validity=None, intersections=[])
    if finite:
        x, y = zip(*finite)
        info["bbox_xyxy"] = [min(x), min(y), max(x), max(y)]
    if len(finite) != len(points) or len(finite) < 3:
        info["geometry_error"] = "Non-finite or malformed coordinates, or fewer than three points"
        return info
    try:
        poly = Polygon(finite)
        info.update(area=poly.area, is_valid=poly.is_valid, validity=explain_validity(poly))
        ring = finite if finite[0] == finite[-1] else finite + finite[:1]
        edges = [(i, LineString((a, b))) for i, (a, b) in enumerate(zip(ring, ring[1:])) if a != b]
        if not edges:
            return info
        tree = STRtree([g for _, g in edges])
        by_identity = {id(g): i for i, (_, g) in enumerate(edges)}
        for i, (segment, edge) in enumerate(edges):
            for hit in tree.query(edge):
                j = by_identity[id(hit)] if hasattr(hit, "geom_type") else int(hit)
                if j <= i:
                    continue
                other, edge2 = edges[j]
                intersection = edge.intersection(edge2)
                adjacent = j == i+1 or (i == 0 and j == len(edges)-1)
                if intersection.is_empty or (adjacent and intersection.geom_type == "Point"):
                    continue
                info["intersections"].append(dict(segments=[segment, other],
                    kind="crossing" if edge.crosses(edge2) else
                    ("nonadjacent_contact" if intersection.geom_type == "Point" else "overlap"),
                    intersection=intersection.__geo_interface__))
    except Exception as exc:
        info["geometry_error"] = f"{type(exc).__name__}: {exc}"
    return info


def stages_for(events, relations, size):
    stages = []
    by_index = {(context(e), e["model_index"]): (e.get("source"), e.get("polygon_id"))
                for e in events if e["event"] == "input_polygon" and e.get("model_index") is not None}
    for i, (e, relation) in enumerate(zip(events, relations)):
        kind = e["event"]
        if kind == "model_contour":
            entries = [("A_model_output", "points", "model_resized_image_pixel"),
                       ("C_inverse_flip", "after_inverse_flip", "model_resized_image_pixel"),
                       ("C_inverse_resize", "after_inverse_resize", "input_image_pixel"),
                       ("C_clipping", "after_clipping", "input_image_pixel")]
        elif kind in {"input_polygon", "response_geometry"}:
            entries = [("D_input_image", "points", "input_image_pixel")]
        elif kind in {"tile_geometry", "roi_prediction"}:
            entries = [("E_original_image", "points", "original_image_pixel"),
                       ("F_normalized", "normalized_points", "original_image_pixel")]
            if e.get("normalization") is None:
                entries[-1] = ("F_checked_without_normalization", "points", "original_image_pixel")
        elif kind == "publication":
            entries = [("G_publication", "points", "original_image_pixel")]
        else:
            continue
        for name, key, space in entries:
            if e.get(key) is None:
                continue
            points = e[key]
            source, output_id = by_index.get((context(e), e.get("model_index")), (None, None))
            extent = e.get("roi") or e.get("tile_extent")
            input_size = e.get("input_size") or ([extent[2]-extent[0], extent[3]-extent[1]] if extent else None)
            stages.append(dict(stage=name, event_index=i, relation=relation, points=points,
                 coordinate_space=space, units="pixel", precision="as_recorded_JSON",
                 image_size=size if space == "original_image_pixel" else
                 e.get("model_size") if space == "model_resized_image_pixel" else input_size,
                 source=e.get("source") or source, polygon_id=e.get("polygon_id") or output_id,
                 **{k:e.get(k) for k in ("tile_id", "model_index", "roi_round",
                   "score", "score_threshold", "roi", "tile_extent", "reason", "bbox_xyxy")},
                 transform={k:e[k] for k in ("scale_factor", "flip", "flip_direction", "img_shape",
                     "ori_shape", "pad_shape", "roi_expand_scale", "tolerance_xy", "normalization") if k in e},
                 analysis=geometry(points)))
    return stages


def draw_stage(path, stage):
    from PIL import Image, ImageDraw

    points = stage["points"]
    bounds = stage["analysis"]["bbox_xyxy"]
    if not bounds:
        return False
    x0, y0, x1, y1 = bounds
    scale = 490 / max(x1-x0, y1-y0, 1)

    def xy(p):
        return (48+(p[0]-x0)*scale, 70+(p[1]-y0)*scale)

    image = Image.new("RGB", (640, 625), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 10), stage["stage"] + " / " + stage["coordinate_space"], fill="black")
    draw.text((12, 32), "Vertex indices follow recorded order. Red: segment intersection.", fill="black")
    for a, b in zip(points, points[1:]+points[:1]):
        if finite_point(a) and finite_point(b):
            ax, ay = xy(a)
            bx, by = xy(b)
            draw.line((ax, ay, bx, by), fill="#3e6790", width=2)
            x, y = (ax+bx)/2, (ay+by)/2
            length = math.hypot(bx-ax, by-ay)
            if length > 8:
                dx, dy = 5*(bx-ax)/length, 5*(by-ay)/length
                draw.polygon([(x+dx,y+dy),(x-dx-dy,y-dy+dx),(x-dx+dy,y-dy-dx)], fill="#3e6790")
    for i, p in enumerate(points):
        if finite_point(p):
            x, y = xy(p)
            draw.ellipse((x-2,y-2,x+2,y+2), fill="black")
            draw.text((x+3,y-10), str(i), fill="black")
    for crossing in stage["analysis"]["intersections"]:
        hit = crossing["intersection"]
        if hit["type"] == "Point":
            x, y = xy(hit["coordinates"])
            draw.ellipse((x-5,y-5,x+5,y+5), outline="red", width=2)
        elif hit["type"] == "LineString":
            draw.line([xy(p) for p in hit["coordinates"]], fill="red", width=4)
    image.save(path)
    return True


def image_evidence(args, out, image_size, tiles, events, area, header, missing):
    from PIL import Image, ImageDraw
    import numpy as np

    original_hash = digest(args.original)
    with Image.open(args.original) as image:
        if list(image.size) != image_size:
            raise ValueError("Original image size does not match the submitted manifest")
        bits = getattr(image, "tag_v2", {}).get(258)
        meta = dict(sha256=original_hash, mode=image.mode, bands=image.getbands(), size=image.size,
                    tiff_bits_per_sample=bits, submitted_hash_match=(
                        original_hash == header["original_upload_sha256"]
                        if header.get("original_upload_sha256") else None))
        if meta["submitted_hash_match"] is not True:
            missing.append("实际上传原图字节未获证实，提供的是用户指定文件")
        if not args.crop_only:
            suffix = args.original.suffix.lower()
            shutil.copyfile(args.original, out / ("original" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else "")))
        extents = {tuple(t): [] for t in tiles}
        for e in events:
            if e.get("roi") and isinstance(e["roi"], (list, tuple)) and len(e["roi"]) == 4:
                extents.setdefault(tuple(e["roi"]), [])
            if e["event"] == "roi_attempts":
                for attempt in e.get("attempts", []):
                    if isinstance(attempt.get("roi"), (list, tuple)) and len(attempt["roi"]) == 4:
                        extents.setdefault(tuple(attempt["roi"]), [])
        for e in events:
            extent = tuple(e.get("roi") or e.get("tile_extent") or [])
            if extent in extents and e.get("input_pixel_sha256"):
                extents[extent].append(e["input_pixel_sha256"])
        crops = []
        for i, (extent, recorded) in enumerate(sorted(extents.items()), 1):
            x0, y0, x1, y1 = extent
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                missing.append(f"裁区超出原图范围 {extent}")
                continue
            name = f"reconstructed-{i:03d}.png"
            crop = image.crop(extent).convert("RGB")
            crop.save(out / name)
            sha = hashlib.sha256(np.ascontiguousarray(np.asarray(crop)[:, :, ::-1]).tobytes()).hexdigest()
            crops.append(dict(file=name, extent=extent, classification="reconstructed",
                              bgr_sha256=sha, recorded_input_sha256=sorted(set(recorded)),
                              exact_input_pixel_match=sha in recorded if recorded else None))
        if area or extents:
            boxes = list(extents) + ([area] if area else [])
            x0 = max(0, math.floor(min(b[0] for b in boxes))-24)
            y0 = max(0, math.floor(min(b[1] for b in boxes))-24)
            x1 = min(image.width, math.ceil(max(b[2] for b in boxes))+24)
            y1 = min(image.height, math.ceil(max(b[3] for b in boxes))+24)
            if x1 > x0 and y1 > y0:
                canvas = image.crop((x0,y0,x1,y1)).convert("RGB")
                canvas.thumbnail((1200,1200))
                draw = ImageDraw.Draw(canvas)
                for i, extent in enumerate(sorted(extents), 1):
                    a,b,c,d = extent
                    coords = ((a-x0)*canvas.width/(x1-x0),(b-y0)*canvas.height/(y1-y0),
                              (c-x0)*canvas.width/(x1-x0),(d-y0)*canvas.height/(y1-y0))
                    draw.rectangle(coords, outline="cyan" if extent in tiles else "orange", width=2)
                    draw.text(coords[:2], f"{i:03d}", fill="white", stroke_width=1, stroke_fill="black")
                canvas.save(out / "extents.png")
                meta["extent_overlay"] = dict(origin=[x0,y0], extent=[x0,y0,x1,y1],
                                               legend={"cyan":"tile","orange":"ROI"})
    missing.append("模型归一化张量未采集，裁图为重新解码结果，像素一致性见各图哈希")
    meta["crops"] = crops
    return meta


def runtime_excerpt(path, session, destination):
    # Export structured facts from known service messages. Arbitrary print,
    # traceback and environment dumps may contain credentials.
    patterns = {
        "runtime_configuration": r"Service configuration fusion_build=([\w.-]+) fusion_policy=([\w.-]+)",
        "batch_summary": r"Batch finalized session=['\"]?([\w-]+)['\"]? .*?status=([\w_]+) "
                         r"tiles=(\d+/\d+) final_polygons=(\d+) pending_review=(\d+)",
        "contour_decision": r"Contour session=([\w-]+) stage=([\w_]+) tile=([\w-]+) "
                            r".*?action=([\w_]+) reason=([\w_]+)",
    }
    configuration = None
    matches = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            for kind, pattern in patterns.items():
                match = re.search(pattern, line)
                if not match:
                    continue
                if kind == "runtime_configuration":
                    configuration = (number, match.groups())
                elif match[1] == session:
                    matches.append((kind, number, match.groups()))
    if matches and configuration and configuration[0] < matches[0][1]:
        matches.insert(0, ("runtime_configuration", *configuration))
    destination.write_text("".join(f"{kind} line={line}: {' '.join(fields)}\n" for kind,line,fields in matches),
                           encoding="utf-8")
    return bool(matches)


def collect(args, path):
    manifest = read_json(args.manifest)
    if manifest.get("session_id") != args.session_id:
        raise ValueError("Manifest session does not match --session-id")
    result = read_json(args.result) if args.result else None
    if result is not None and (result.get("session_id") != args.session_id or result.get("final") is not True):
        raise ValueError("Expected a final result from the same session")
    header, markers, area, related, events, relations = collect_events(path, args.session_id, args.source, result)
    recorded = header.get("manifest") or {}
    def tiles_by_id(m):
        return {t["tile_id"]: [t["x"],t["y"],t["x"]+t["width"],t["y"]+t["height"]] for t in m["tiles"]}
    tiles = tiles_by_id(manifest)
    size = [manifest["width"], manifest["height"]]
    if recorded and (tiles_by_id(recorded) != tiles or any(
            recorded[k] != manifest.get(k, .5 if k == "score_threshold" else None)
            for k in ("width", "height", "score_threshold", "tile_count") if k in recorded)):
        raise ValueError("Submitted manifest differs from audit dimensions, tiles or threshold")
    if result and result.get("image") and any(result["image"].get(k) != manifest[k] for k in ("width","height")):
        raise ValueError("Final result dimensions differ from submitted manifest")
    if any(s.split("/")[0] not in tiles for s in args.source):
        raise ValueError("Source tile missing from submitted manifest")
    missing = []
    if "capacity_reached" in markers:
        missing.append("审计已达到容量上限并截断")
    if "unreadable_audit_line" in markers:
        missing.append("审计包含不可解析行")
    if "batch_final" not in markers:
        missing.append("未记录批次结束事件")
    if result is None:
        missing.append("未提供最终 HTTP 响应")
    missing.append("模型内部 ROI 局部顶点和解码中间态未观测，最早观测为模型适配层收到的顶点")
    if result:
        for p in result.get("polygons", []):
            if set(p.get("original_polygon_ids", [])) & related and not any(
                    e["event"] == "publication" and e.get("polygon_id") == p["id"] for e in events):
                events.append(dict(event="publication", session_id=args.session_id, polygon_id=p["id"],
                                   points=p["points"], sources=p["original_polygon_ids"],
                                   score=p.get("score"), reason=p.get("fusion_method"),
                                   record_origin="provided_final_result"))
                relations.append("provided_final_result")
    for source in args.source:
        if not any(e["event"] == "publication" and source in refs(e) for e in events):
            rejected = [e for e in events if e["event"] == "tile_geometry"
                        and e.get("source") == source and e.get("action") == "filter"]
            if rejected:
                reason = rejected[-1].get("validity") or rejected[-1].get("reason")
                conclusions_for_source = f"{source}：融合前校验已拒绝（{reason}），无最终发布记录。"
                missing.append(conclusions_for_source)
            else:
                missing.append(source + " 无最终发布记录，过滤原因或审计状态未知")
    stages = stages_for(events, relations, size)
    conclusions = []
    for source in args.source:
        indexes = {(context(e),e["model_index"]) for e in events
                   if e.get("source") == source and e.get("model_index") is not None}
        own = [s for s in stages if s["stage"] != "G_publication" and
               (s["source"] == source or (context(events[s["event_index"]]),s["model_index"]) in indexes)]
        names = ["A_model_output","C_inverse_flip","C_inverse_resize","C_clipping",
                 "D_input_image","E_original_image"]
        chain = {s["stage"]:s for s in own}
        absent = [name for name in names if name not in chain]
        if absent:
            missing.append(source + " 缺少阶段 " + ", ".join(absent))
        prior_complete = len(indexes) == 1 and len(chain) == len(own)
        conclusion = ("已记录阶段未检出自交，缺失阶段未知。" if own else "未找到可关联的顶点证据。")
        for name in names + ["F_normalized", "F_checked_without_normalization"]:
            if name not in chain:
                if name in names:
                    prior_complete = False
                continue
            analysis = chain[name]["analysis"]
            validity = analysis.get("validity") or ""
            if "self-intersection" in validity.lower() or any(
                    h["kind"] == "crossing" for h in analysis["intersections"]):
                conclusion = (f"首次在连续可观察链的 {name} 检出自交。" if prior_complete and name != names[0]
                              else f"最早已记录的自交阶段为 {name}，更上游未知。")
                break
            if analysis["is_valid"] is None:
                prior_complete = False
        conclusions.append(f"{source}：{conclusion}")
    parent = args.output or default_output(args.session_id)
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="case-", dir=parent))
    images = out / "images"
    images.mkdir()
    archive = out.with_suffix(".zip")
    try:
        (out/"manifest_submitted.json").write_text(json.dumps(clean(manifest), indent=2), encoding="utf-8")
        raw_events = [e for e,r in zip(events,relations) if r != "provided_final_result"]
        with (out/"events.jsonl").open("w", encoding="utf-8") as stream:
            for e in raw_events:
                stream.write(json.dumps(clean(e), ensure_ascii=False, allow_nan=False)+"\n")
        if result:
            write_json(out/"result_excerpt.json", dict(session_id=args.session_id,
                polygons=[p for p in result.get("polygons", []) if set(p.get("original_polygon_ids", [])) & related],
                diagnostics=[d for d in result.get("diagnostics", []) if refs(d) & related]))
        for i, stage in enumerate(stages, 1):
            name = f"stage-{i:04d}.png"
            if draw_stage(images/name, stage):
                stage["figure"] = "images/"+name
        write_json(out/"stages.json", stages)
        meta = image_evidence(args, images, size, list({tuple(tiles[s.split('/')[0]]) for s in related
                              if s.split('/')[0] in tiles}), events, area, header, missing)
        try:
            draw_overlay(args.original, events, area, images/"contour-comparison.png")
        except ValueError:
            missing.append("没有足够的原图定位信息生成轮廓叠加图")
        if args.runtime_log:
            if not runtime_excerpt(args.runtime_log, args.session_id, out/"runtime_excerpt.txt"):
                missing.append("运行日志无可确认属于本批次的结构化摘要")
        else:
            missing.append("未提供运行日志")
        versions = {"python": python_version()}
        for key, package in (("torch","torch"),("mmcv","mmcv"),("mmcv-full","mmcv-full"),("shapely","shapely")):
            try:
                versions[key] = version(package)
            except PackageNotFoundError:
                versions[key] = None
        end = next((e for e in reversed(events) if e["event"] == "batch_final"), {})
        keys = ("fusion_build","fusion_policy","model_version","config_name","checkpoint_name",
                "runtime_versions","code_version","diagnostics_version")
        config = {k:header.get(k) or end.get(k) or (result or {}).get(k) for k in keys}
        missing.extend(f"原运行未记录 {k}" for k,v in config.items() if v is None)
        write_json(out/"configuration.json", dict(original_run=config, export_versions=versions,
                   observed_detector_settings=[{"event_index":i, "tile_id":e.get("tile_id"), "roi":e.get("roi"),
                                                "model_test_cfg":e["model_test_cfg"]}
                                               for i,e in enumerate(events) if e.get("model_test_cfg")],
                   submitted_manifest_parameters={k:manifest.get(k) for k in
                                                  ("score_threshold","timeout_seconds","tile_count","width","height")}))
        (out/"report.txt").write_text("\n".join([
            f"批次 {args.session_id}，来源 {', '.join(args.source)}",
            *conclusions, "", "缺失或未确认：", *missing, "",
            "ROI 内预测仅为上下文候选，触发来源不能证明建筑身份。",
            "原始记录为所提供审计的筛选摘录，敏感字段已剔除。未重新推理。",
            "上下文图的青框为切片，橙框为 ROI。对比图绿色为最终发布。", ""
        ]), encoding="utf-8")
        inventory = []
        for file in sorted(out.rglob("*")):
            if file.is_file():
                relative = file.relative_to(out).as_posix()
                recorded_file = (relative in {"events.jsonl","manifest_submitted.json","result_excerpt.json",
                                              "runtime_excerpt.txt"} or relative.startswith("images/original"))
                inventory.append(dict(path=relative, bytes=file.stat().st_size, sha256=digest(file),
                                      classification="original_record" if recorded_file else "reconstructed"))
        write_json(out/"case_manifest.json", dict(session_id=args.session_id, case_id=out.name,
                   sources=args.source, related_sources=sorted(related), audit_name=path.name,
                   event_relations=relations[:len(raw_events)], original_image=meta, files=inventory,
                   manifest_inventory_note="The inventory excludes case_manifest.json itself.",
                   unavailable=missing, unavailable_classification="unavailable",
                   coordinates="pixel XY; bbox/extent XYXY; vertex and segment indices zero-based",
                   replayed=False))
        temporary_zip = out / "bundle.incomplete"
        with zipfile.ZipFile(temporary_zip, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for file in sorted(out.rglob("*")):
                if file.is_file() and file != temporary_zip:
                    bundle.write(file, file.relative_to(out.parent))
        os.link(temporary_zip, archive)
        temporary_zip.unlink()
    except Exception as exc:
        (out/"EXPORT_FAILED.txt").write_text(f"Export incomplete: {type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect","list"), nargs="?", default="collect")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--audit", type=Path, required=True)
    for name in ("original", "manifest", "result", "runtime-log", "output"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--crop-only", action="store_true")
    parser.add_argument("--tile-id")
    coordinates = parser.add_mutually_exclusive_group()
    coordinates.add_argument("--point", nargs=2, type=float)
    coordinates.add_argument("--bbox", nargs=4, type=float)
    args = parser.parse_args()
    try:
        default_output(args.session_id)
        path = audit_path(args.audit, args.session_id)
        if args.mode == "list":
            area = args.bbox or (args.point*2 if args.point else None)
            if area and (not all(map(math.isfinite, area)) or area[0]>area[2] or area[1]>area[3]):
                raise ValueError("Expected finite ordered original-image coordinates")
            rows, markers = list_cases(path,args.session_id,args.tile_id,area)
            print(json.dumps(dict(records=clean(rows), audit_truncated="capacity_reached" in markers,
                                  batch_final_recorded="batch_final" in markers,
                                  unreadable_audit_lines="unreadable_audit_line" in markers),
                             ensure_ascii=True, indent=2))
            return
        if not args.original or not args.manifest or not args.source:
            raise ValueError("collect requires --original, --manifest and at least one --source")
        if not all(SOURCE.fullmatch(value) for value in args.source):
            raise ValueError("Source must be TILE_ID/POLYGON_ID")
        args.source = sorted(set(args.source))
        print(collect(args,path))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f"Evidence export failed: {exc}\n")


if __name__ == "__main__":
    main()

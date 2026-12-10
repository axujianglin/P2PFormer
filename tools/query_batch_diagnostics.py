"""Locate observed batch contours by source, final ID, or original-image area."""
import argparse
import json
import math
from pathlib import Path


def query(events, source=None, final_id=None, area=None):
    def references(e):
        return set(e.get("sources") or []) | ({e["source"]} if e.get("source") else set())

    def intersects(e):
        bounds = e.get("original_bbox_xyxy")
        return bool(bounds and len(bounds) == 4 and bounds[0] <= area[2] and
                    bounds[2] >= area[0] and bounds[1] <= area[3] and bounds[3] >= area[1])

    def prediction_key(e):
        if e.get("model_index") is None:
            return None
        return (e.get("tile_id"), tuple(e.get("roi") or []), e.get("roi_round"),
                tuple(e.get("sources") or []), e["model_index"])

    sources = {source} if source else set()
    matched = set()
    for i, e in enumerate(events):
        if final_id and (e.get("output_id") == final_id or
                         e["event"] == "publication" and e.get("polygon_id") == final_id):
            matched.add(i)
        if area and intersects(e):
            matched.add(i)
    for i in matched:
        sources.update(references(events[i]))
    keys = {prediction_key(events[i]) for i in matched} - {None}
    for e in events:
        if prediction_key(e) in keys:
            sources.update(references(e))
    publications = [e for e in events if e["event"] == "publication" and sources & references(e)]
    for e in publications:
        sources.update(references(e))
    matched.update(i for i, e in enumerate(events) if sources & references(e))
    keys.update({prediction_key(events[i]) for i in matched} - {None})
    matched.update(i for i, e in enumerate(events) if prediction_key(e) in keys)
    contexts = {(events[i].get("tile_id"), tuple(events[i].get("roi") or []),
                 tuple(events[i].get("sources") or [])) for i in matched}
    for i, e in enumerate(events):
        if e["event"] not in {"detector_observation", "inference_input", "inference_output", "tile_failure"}:
            continue
        tile = e.get("tile_id")
        context = (tile, tuple(e.get("roi") or []), tuple(e.get("sources") or []))
        extent = e.get("tile_extent") or e.get("roi")
        if (context in contexts or any(s.split("/", 1)[0] == tile for s in sources)
                or (area and intersects({"original_bbox_xyxy": extent}))):
            matched.add(i)
    return [e for i, e in enumerate(events) if i in matched]


def draw_overlay(image_path, events, area, output):
    from PIL import Image, ImageDraw

    layers = []
    for e in events:
        kind = e["event"]
        if kind == "model_contour":
            pts = e.get("input_points", [])
        elif kind in {"input_polygon", "response_geometry", "tile_geometry", "roi_prediction", "publication"}:
            pts = e.get("points", [])
        else:
            continue
        if not pts or any(not isinstance(p, (list, tuple)) or len(p) != 2 or
                          not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)
                          for p in pts):
            continue
        if kind in {"model_contour", "input_polygon", "response_geometry"}:
            x, y = (e.get("tile_extent") or e.get("roi") or (0, 0))[:2]
            pts = [[px+x, py+y] for px, py in pts]
        layer = 2 if kind == "publication" else 1 if e.get("action") in {"filter", "abort"} else 0
        layers.append((layer, pts))
    with Image.open(image_path) as image:
        from math import ceil, floor
        bounds = []
        if area:
            bounds.extend((area[:2], area[2:]))
        bounds.extend(p for _, points in layers for p in points
                      if 0 <= p[0] <= image.width and 0 <= p[1] <= image.height)
        if not bounds:
            raise ValueError("No mapped coordinates are available for an overlay")
        x0 = max(0, floor(min(x for x, _ in bounds))-40)
        y0 = max(0, floor(min(y for _, y in bounds))-40)
        x1 = min(image.width, ceil(max(x for x, _ in bounds))+40)
        y1 = min(image.height, ceil(max(y for _, y in bounds))+40)
        crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    crop.thumbnail((1200, 1200))
    panel = Image.new("RGB", (max(crop.width, 280), crop.height+26), "#182431")
    panel.paste(crop, (0, 26))
    ink = ImageDraw.Draw(panel)
    for layer, points in sorted(layers, key=lambda item: item[0]):
        xy = [(max(-2, min(crop.width+2, (x-x0)*crop.width/(x1-x0))),
               26+max(-2, min(crop.height+2, (y-y0)*crop.height/(y1-y0)))) for x, y in points]
        ink.line(xy+xy[:1], fill=("#65cfff", "#ff835b", "#89ff81")[layer], width=2)
    for x, label, color in ((8, "Observed", "#65cfff"), (90, "Rejected", "#ff835b"), (175, "Final", "#89ff81")):
        ink.text((x, 6), label, fill=color)
    panel.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--session", required=True)
    selectors = parser.add_mutually_exclusive_group(required=True)
    selectors.add_argument("--source", metavar="TILE_ID/POLYGON_ID")
    selectors.add_argument("--final-id")
    selectors.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    selectors.add_argument("--bbox", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    if (not args.session or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                               for c in args.session)):
        parser.error("Invalid session ID")
    if bool(args.image) != bool(args.overlay):
        parser.error("--image and --overlay must be supplied together")
    matches = sorted(args.directory.glob(f"{args.session}-*.jsonl"))
    if len(matches) != 1:
        parser.error("Missing audit (disabled, missing file or write failure)" if not matches else
                     "Multiple audit files for this session: " + ", ".join(map(str, matches)))
    events = [json.loads(line) for line in matches[0].read_text(encoding="utf-8-sig").splitlines()]
    area = args.bbox or (args.point * 2 if args.point else None)
    if area and (not all(math.isfinite(v) for v in area)
                 or area[0] > area[2] or area[1] > area[3]):
        parser.error("Expected finite, ordered original-image coordinates")
    selected = query(events, args.source, args.final_id, area)
    kinds = {e["event"] for e in events}
    gaps = ["pre_nms_unobserved",
            "spatial_search_uses_bbox_and_cannot_locate_predictions_without_finite_coordinates"]
    if "capacity_reached" in kinds:
        gaps.append("audit_truncated")
    if "batch_final" not in kinds:
        gaps.append("final_audit_missing")
    if not any(e.get("diagnostics_version", 0) >= 2 for e in events):
        gaps.append("historic_audit_schema_may_lack_coordinates_and_index_mapping")
    if "unserializable_evidence" in kinds:
        gaps.append("some_events_not_serialized")
    if not any(e["event"] == "model_contour" for e in selected):
        gaps.append("no_matching_raw_contour_record")
    result = json.dumps(dict(session_id=args.session, audit_file=str(matches[0]),
                             limitations=gaps, events=selected), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
    if args.overlay:
        try:
            draw_overlay(args.image, selected, area, args.overlay)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot create overlay: {exc}")


if __name__ == "__main__":
    main()

"""Compare exported final snapshots by source components and polygon geometry."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(old_dir, new_dir, analysis, out):
    dirs = (old_dir, new_dir)
    snapshots = [read(p / "result_raw.json") for p in dirs]
    manifests = [read(p / "manifest.json") for p in dirs]
    for s, m in zip(snapshots, manifests):
        if not s["final"] or s["session_id"] != m["session_id"]:
            raise ValueError("Expected matching terminal snapshot and manifest")
    polygons = [s["polygons"] for s in snapshots]
    invalid = [{src for d in s["diagnostics"] if d["reason"] == "invalid_geometry"
                for src in d["sources"]} for s in snapshots]
    sources = [{src for p in ps for src in p["original_polygon_ids"]} for ps in polygons]
    by_source = defaultdict(list)
    geometry, links = {}, defaultdict(set)
    prior_groups = {r["id"]: r["group"] for r in analysis["rows"]}
    group_sources = [set(d["sources"]) for d in analysis["groups"]]
    for side, ps in enumerate(polygons):
        for i, p in enumerate(ps):
            node = side, i
            geometry[node] = Polygon(p["points"])
            for src in p["original_polygon_ids"]:
                peers = by_source[1-side, src]
                links[node].update(peers)
                for peer in peers:
                    links[peer].add(node)
                by_source[side, src].append(node)
    # Geometric proximity is a lead for unmatched records. Keep ambiguity
    # explicit instead of silently asserting that a nearby roof is the same.
    unmatched = [n for n in geometry if not links[n]]
    possible = defaultdict(list)
    for (side, i) in unmatched:
        if side:
            continue
        a = geometry[side, i]
        for node in unmatched:
            if not node[0]:
                continue
            b = geometry[node]
            if a.intersection(b).area >= .5 * min(a.area, b.area):
                possible[side, i].append(polygons[node[0]][node[1]]["id"])
                possible[node].append(polygons[side][i]["id"])

    rows, unseen = [], set(geometry)
    while unseen:
        start = min(unseen)
        group, stack = {start}, [start]
        while stack:
            for n in links[stack.pop()] - group:
                group.add(n)
                stack.append(n)
        unseen -= group
        before, after = [[polygons[s][i] for s, i in sorted(group) if s == side]
                         for side in (0, 1)]
        p0, p1 = [sum(p["review_status"] == "pending_review" for p in ps)
                  for ps in (before, after)]
        ids = [{src for p in ps for src in p["original_polygon_ids"]}
               for ps in (before, after)]
        diagnostics = [[d for d in s["diagnostics"] if ids[i].intersection(d["sources"])]
                       for i, s in enumerate(snapshots)]
        if not before or not after:
            if possible[start]:
                category = "uncertain"
            elif not before and ids[1] <= invalid[0]:
                category = "previously_rejected"
            else:
                category = "missing_from_snapshot" if before else "new_in_snapshot"
        elif len(before) < len(after):
            category = "split"
        elif len(before) > len(after):
            # Source grouping proves a merge, but cannot prove roof identity.
            category = "merge_review_identity"
        elif p1 > p0:
            category = "confirmed_to_pending"
        elif p0 > p1:
            category = "pending_to_confirmed"
        else:
            category = "unchanged" if before[0]["points"] == after[0]["points"] else "geometry_changed"
        footprint = [unary_union([geometry[n] for n in group if n[0] == side])
                     for side in (0, 1)]
        union = footprint[0].union(footprint[1])
        iou = footprint[0].intersection(footprint[1]).area / union.area
        if before and after and (len(before) == len(after) > 1 or iou < .25):
            category = "uncertain"
        rows.append(dict(category=category, old_groups=sorted({prior_groups[p["id"]] for p in before
                         if p["id"] in prior_groups}), before=before, after=after,
                         pending_before=p0, pending_after=p1, pending_delta=p1-p0,
                         footprint_iou=iou, diagnostics_before=diagnostics[0],
                         diagnostics_after=diagnostics[1], possible_geometric_matches=possible[start]))
    focus = {}
    for n in (6, 8, 13, 17, 23, 33, 39, 41, 48, 49, 50):
        src = group_sources[n-1]
        focus[f"G{n:02d}"] = [
            [dict(id=p["id"], status=p["review_status"], sources=p["original_polygon_ids"])
             for p in ps if src.intersection(p["original_polygon_ids"])]
            for ps in polygons]
    totals = defaultdict(Counter)
    for r in rows:
        totals[r["category"]].update(components=1, old_contours=len(r["before"]),
            new_contours=len(r["after"]), old_pending=r["pending_before"],
            new_pending=r["pending_after"], pending_delta=r["pending_delta"])
    tile_signature = lambda m: sorted(tuple(t[k] for k in ("tile_id", "x", "y", "width", "height"))
                                      for t in m["tiles"])
    summary = dict(sessions=[s["session_id"] for s in snapshots],
                   image_sizes=[s["image"] for s in snapshots],
                   image_sha256=[hashlib.sha256((p/"WHU_Large.tif").read_bytes()).hexdigest()
                                 for p in dirs],
                   same_tile_layout=tile_signature(manifests[0]) == tile_signature(manifests[1]),
                   score_thresholds=[m["score_threshold"] for m in manifests],
                   timeouts=[m["timeout_seconds"] for m in manifests],
                   fusion_versions=[s["fusion_version"] for s in snapshots],
                   visible_sources=[len(x) for x in sources], same_visible_sources=sources[0] == sources[1],
                   rejected_sources=[len(x) for x in invalid], same_rejected_sources=invalid[0] == invalid[1],
                   final_contours=[len(ps) for ps in polygons],
                   pending_contours=[s["pending_review_count"] for s in snapshots],
                   failures=[s["failures"] for s in snapshots],
                   roi_failed_groups=[sum(d["reason"] == "reinference_failed_or_ambiguous"
                                          for d in s["diagnostics"]) for s in snapshots],
                   roi_attempt_reasons=[Counter(a["reason"] for d in s["diagnostics"]
                                                for a in d.get("attempts", [])) for s in snapshots],
                   focus_groups=focus,
                   unknown=["checkpoint hash", "deployed commit", "uploaded PNG hash",
                            "raw prediction count", "rejected points", "raw ROI candidates",
                            "true building count"], categories=totals)
    out.mkdir(parents=True, exist_ok=True)
    (out/"changes.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2),
                                   encoding="utf-8")
    with (out/"changes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["category", "old_groups", "old_ids", "new_ids", "sources", "pending_before",
                  "pending_after", "pending_delta", "footprint_iou", "new_reasons"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(
                **{k:r[k] for k in fields if k in r},
                old_ids=[p["id"] for p in r["before"]], new_ids=[p["id"] for p in r["after"]],
                sources=sorted({s for p in r["before"]+r["after"] for s in p["original_polygon_ids"]}),
                new_reasons=[d["reason"] for d in r["diagnostics_after"]]))
    examples = [
        dict(old_groups=[n], **{
            name: [p for p in ps if group_sources[n-1].intersection(p["original_polygon_ids"])]
            for name, ps in zip(("before", "after"), polygons)
        }) for n in (6, 8, 13, 23, 33, 39, 48, 50)
    ]
    examples += [r for r in rows if r["category"] == "confirmed_to_pending"][:4]
    with Image.open(old_dir/"WHU_Large.tif") as im:
        sheet = Image.new("RGB", (780, 160*((len(examples)+1)//2)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(examples):
            points = [pt for p in row["before"]+row["after"] for pt in p["points"]]
            x = max(0, int(min(p[0] for p in points))-20)
            y = max(0, int(min(p[1] for p in points))-20)
            crop = im.crop((x, y, min(im.width, int(max(p[0] for p in points))+21),
                            min(im.height, int(max(p[1] for p in points))+21))).convert("RGB")
            thumb = crop.copy()
            thumb.thumbnail((190, 130))
            for j, name in enumerate(("before", "after")):
                dx, dy = i%2*390+j*195, i//2*160
                sheet.paste(thumb, (dx, dy+20))
                draw.text((dx, dy), f"{row['old_groups'] or ['edge/ROI']} {name}", fill="black")
                for p in row[name]:
                    xy = [(dx+(a-x)*thumb.width/crop.width, dy+20+(b-y)*thumb.height/crop.height)
                          for a, b in p["points"]]
                    draw.line(xy+xy[:1], fill="red" if p["review_status"] == "pending_review"
                              else "cyan", width=2)
        sheet.save(out/"overlays.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "analysis", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.old, args.new, read(args.analysis), args.out)

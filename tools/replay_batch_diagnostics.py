"""Compare a saved final snapshot offline, or rerun its pixels through the GPU service."""
import argparse
import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def replay_group(session_id, image, tiles, members, neighbors, attempts):
    from service.fusion import reconcile

    results = {}
    origins = {}
    for p in members + neighbors:
        source = p["original_polygon_ids"][0]
        tid, pid = source.split("/", 1)
        t = tiles[tid]
        if p in neighbors:
            # These are visible footprints, not the lost raw tile predictions.
            tid = "context-" + p["id"]
            tiles = dict(tiles, **{tid: SimpleNamespace(x=0, y=0, **image)})
            t = tiles[tid]
            pid = p["id"]
        else:
            origins[source] = p["id"]
        results.setdefault(tid, []).append(SimpleNamespace(
            id=pid, score=p["score"], score_cls=p["score_cls"],
            points=[[x-t.x, y-t.y] for x, y in p["points"]]))
    by_roi = {tuple(a["roi"]): a for a in attempts}

    def infer(roi):
        # Reproduce recorded failure categories with synthetic geometry only.
        from service.fusion import ReinferenceUnavailable
        a = by_roi.get(tuple(roi))
        if not a:
            raise ReinferenceUnavailable("historical_roi_predictions_unavailable")
        if a["reason"] == "reinference_exception":
            raise RuntimeError("historical failure")
        if a["reason"] == "zero_predictions":
            return []
        if (a["reason"] != "validation_rejected" or not a.get("rejected")
                or set(a["rejected"]) - {"invalid_geometry", "insufficient_source_coverage"}):
            raise ReinferenceUnavailable("historical_roi_predictions_unavailable")
        return [SimpleNamespace(points=points, score=.9, score_cls=.9)
                for reason, points in (
                    ("invalid_geometry", [[1, 1], [2, 1], [3, 1]]),
                    ("insufficient_source_coverage", [[1, 1], [3, 1], [3, 3]]),
                ) if reason in a["rejected"]]

    output, diagnostics = reconcile(session_id, **image, tiles=tiles,
                                    results=results, reinfer=infer, policy="evidence")
    return ([p for p in output if set(p["original_polygon_ids"]).intersection(origins)],
            [d for d in diagnostics if set(d["sources"]).intersection(origins)])


def compare(directory, out):
    from PIL import Image, ImageDraw
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    s = load(directory / "result_raw.json")
    manifest = load(directory / "manifest.json")
    tiles = {t["tile_id"]: SimpleNamespace(**t) for t in manifest["tiles"]}
    groups = [d for d in s["diagnostics"] if d["reason"] == "reinference_failed_or_ambiguous"]
    vector = [(p, Polygon(p["points"])) for p in s["polygons"]]
    rows = []
    image = Image.open(directory / "WHU_Large.tif")
    panels = []
    for index, group in enumerate(groups, 1):
        sources = set(group["sources"])
        members = [p for p, _ in vector if sources.intersection(p["original_polygon_ids"])]
        if not members:
            continue
        footprint = unary_union([Polygon(p["points"]) for p in members])
        neighbors = [p for p, g in vector if p not in members and g.distance(footprint) <= 2]
        polygons, diagnostics = replay_group(s["session_id"], s["image"], tiles,
                                             members, neighbors, group["attempts"])
        rows.append(dict(group=index, before=members, after=polygons, diagnostics=diagnostics,
                         outcome="replaced" if len(polygons) < len(members) else "retained"))
        if index in {6, 8, 13, 23, 33, 39, 48, 50}:
            from math import floor, ceil
            x0, y0, x1, y1 = footprint.bounds
            x, y = max(0, floor(x0)-24), max(0, floor(y0)-24)
            crop = image.crop((x, y, min(image.width, ceil(x1)+24),
                               min(image.height, ceil(y1)+24))).convert("RGB")
            panel = Image.new("RGB", (360, 158), "white")
            for offset, items, label in ((0, members, "before"), (180, polygons, "replay")):
                thumb = crop.copy()
                thumb.thumbnail((174, 134))
                panel.paste(thumb, (offset, 20))
                draw = ImageDraw.Draw(panel)
                draw.text((offset, 2), f"G{index:02d} {label} ({len(items)})", fill="black")
                for p in neighbors + items:
                    points = [(offset + (px-x)*thumb.width/crop.width,
                               20+(py-y)*thumb.height/crop.height) for px, py in p["points"]]
                    draw.line(points + points[:1], fill="cyan" if p in neighbors else "red", width=2)
            panels.append(panel)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(dict(
        mode="saved_geometry_with_simulated_roi_failures",
        unknown=["rejected_raw_geometry", "historical_raw_roi_predictions", "unpublished_neighbors"],
        groups=rows), indent=2), encoding="utf-8")
    if panels:
        sheet = Image.new("RGB", (720, 158*((len(panels)+1)//2)), "white")
        for i, panel in enumerate(panels):
            sheet.paste(panel, (i%2*360, i//2*158))
        sheet.save(out / "overlays.png")
    print("Group comparison:", [(r["group"], len(r["before"]), len(r["after"]))
                                for r in rows if r["outcome"] == "replaced"])


def rerun(directory, out):
    """Use the production app, decoder and model with a fresh session."""
    from service.__main__ import initialize_device
    from service.config import ServiceSettings

    out.mkdir(parents=True, exist_ok=True)
    os.environ["P2PFORMER_BATCH_DIAGNOSTICS_DIR"] = str(out.resolve())
    settings = ServiceSettings.from_env()
    initialize_device(settings.device)
    import cv2
    import httpx
    from service.app import create_app, _decode_image

    source = directory / "WHU_Large.tif"
    manifest = load(directory / "manifest.json")
    manifest.pop("original", None)
    manifest.update(session_id=str(uuid4()), timeout_seconds=3600)
    sid = manifest["session_id"]
    base = "/v1/auto/batches"
    image = _decode_image(source.read_bytes(), source.name)
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    async def execute():
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://batch-replay", headers=headers) as client:
                return await submit(client)

    async def submit(client):
        health = (await client.get("/health")).json()
        if health["status"] != "ready":
            raise RuntimeError("Service health: " + health["status"])
        with source.open("rb") as file:
            (await client.post(base, data={"manifest": json.dumps(manifest)},
                               files={"original": (source.name, file)})).raise_for_status()
        for t in manifest["tiles"]:
            x, y = t["x"], t["y"]
            ok, encoded = cv2.imencode(".png", image[y:y+t["height"], x:x+t["width"]])
            if not ok:
                raise RuntimeError("Could not encode tile " + t["tile_id"])
            (await client.put(f'{base}/{sid}/tiles/{t["tile_id"]}',
                              files={"image": ("tile.png", encoded.tobytes())})).raise_for_status()
        deadline = time.monotonic() + 3660
        while not (await client.get(f"{base}/{sid}")).raise_for_status().json()["final"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("Batch replay did not reach a final state")
            await asyncio.sleep(1)
        return (await client.get(f"{base}/{sid}/result")).raise_for_status().json()

    result = asyncio.run(execute())
    (out / "result_raw.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if source.resolve() != (out / source.name).resolve():
        shutil.copyfile(source, out / source.name)
    print(sid, result["status"], result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "rerun"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (compare if args.mode == "compare" else rerun)(args.directory, args.out)

"""Deterministic, conservative server-side polygon reconciliation."""
import hashlib
import json
import math
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union


def stable_id(session, sources):
    return 'building_' + hashlib.sha256(json.dumps([session, sorted(sources)], separators=(',', ':')).encode()).hexdigest()[:24]


class ReinferenceUnavailable(Exception):
    """A crop could not be evaluated within the batch's execution limits."""


def _records(width, height, tiles, results):
    records = []
    diagnostics = []
    for tid in sorted(results):
        t = tiles[tid]
        for p in results[tid]:
            points = [[x + t.x, y + t.y] for x, y in p.points]
            g = Polygon(points)
            source = tid + '/' + p.id
            if not g.is_valid or g.area <= 0:
                diagnostics.append({'reason': 'invalid_geometry', 'sources': [source]})
                continue
            # Only internal tile edges indicate a potentially truncated building.
            margin = max(2, min(16, min(t.width, t.height) * .02))
            clipped = any((t.x > 0 and x <= margin) or (t.y > 0 and y <= margin) or
                          (t.x + t.width < width and x >= t.width - margin) or
                          (t.y + t.height < height and y >= t.height - margin)
                          for x, y in p.points)
            records.append(dict(g=g, points=points, score=p.score, score_cls=p.score_cls,
                                sources=[source], tile_ids=[tid], clipped=clipped))
    return records, diagnostics


def _polygon(session, record, sources, tile_ids, method, confirmed):
    x0, y0, x1, y1 = record['g'].bounds
    return dict(id=stable_id(session, sources), points=record['points'],
                bbox_xywh=[x0, y0, x1-x0, y1-y0],
                score=record['score'], score_cls=record['score_cls'],
                tile_ids=tile_ids, original_polygon_ids=sources,
                fusion_method=method if confirmed else 'unresolved',
                review_status='confirmed' if confirmed else 'pending_review')


def _pending(session, group):
    return [_polygon(session, r, r['sources'], r['tile_ids'], 'unresolved', False)
            for r in group]


def pending_snapshot(session, width, height, tiles, results):
    records, diagnostics = _records(width, height, tiles, results)
    return sorted(_pending(session, records), key=lambda p: p['id']), diagnostics


def _shared_seam(a, b):
    for left, right in ((a, b), (b, a)):
        if left.x + left.width == right.x:
            low, high = max(left.y, right.y), min(left.y + left.height, right.y + right.height)
            if high > low:
                return LineString([(right.x, low), (right.x, high)])
        if left.y + left.height == right.y:
            low, high = max(left.x, right.x), min(left.x + left.width, right.x + right.width)
            if high > low:
                return LineString([(low, right.y), (high, right.y)])
    return None


def _linked(a, b, tiles):
    ta, tb = a['tile_ids'][0], b['tile_ids'][0]
    ga, gb = a['g'], b['g']
    if ta == tb:
        # The model can produce a roof and a nested fragment in one tile.
        # Containment is candidate evidence only; require crop verification.
        return ga.intersection(gb).area >= .98 * min(ga.area, gb.area)
    if ga.intersection(gb).area >= .5 * min(ga.area, gb.area):
        return True
    if not (a['clipped'] and b['clipped'] and ga.distance(gb) <= 1):
        return False
    seam = _shared_seam(tiles[ta], tiles[tb])
    # Fragments from adjacent tiles must meet along an actual shared edge.
    # A point contact or a near miss elsewhere is insufficient.
    return seam is not None and seam.intersection(
        ga.buffer(.5)).intersection(gb.buffer(.5)).length >= 2


def _cut_edge_evidence(group, records, tiles, width, height):
    """Compare a complete roof with the part visible to the fragment's tile."""
    if len(group) != 2 or group[0]['tile_ids'] == group[1]['tile_ids']:
        return None
    complete = [r for r in group if not r['clipped']]
    if len(complete) != 1:
        return None
    full = complete[0]
    fragment = next(r for r in group if r is not full)
    tile = tiles[fragment['tile_ids'][0]]
    left, top = tile.x, tile.y
    right, bottom = left + tile.width, top + tile.height
    roof, partial = full['g'], fragment['g']
    x0, y0, x1, y1 = roof.bounds
    edges = [
        ('left', left > 0, [(left, top), (left, bottom)], left - x0),
        ('top', top > 0, [(left, top), (right, top)], top - y0),
        ('right', right < width, [(right, top), (right, bottom)], x1 - right),
        ('bottom', bottom < height, [(left, bottom), (right, bottom)], y1 - bottom),
    ]
    contacts = []
    for name, internal, endpoints, extension in edges:
        edge = LineString(endpoints)
        trace = partial.intersection(edge)
        if internal and trace.length > 0:
            contacts.append((name, trace, extension))
    if len(contacts) != 1:
        return None
    name, trace, extension = contacts[0]
    if extension < 2 or any(extra > 0 for edge, _, _, extra in edges if edge != name):
        return None
    visible = roof.intersection(box(left, top, right, bottom))
    shared = visible.intersection(partial).area
    coverage = shared / partial.area
    visible_iou = shared / visible.union(partial).area
    cut_overlap = roof.intersection(trace).length
    outside_fraction = 1 - visible.area / roof.area
    if (coverage < .9 or visible_iou < .85 or cut_overlap < 2
            or cut_overlap < .9 * trace.length or outside_fraction < .1):
        return None
    footprint = roof.union(partial)
    if any(r['g'].distance(footprint) <= 2 for r in records
           if all(r is not member for member in group)):
        return None
    return full, dict(edge=name, fragment_coverage=coverage, visible_iou=visible_iou,
                      cut_length=trace.length, cut_overlap=cut_overlap,
                      roof_fraction_outside_tile=outside_fraction,
                      retained_source=full['sources'][0])


def reconcile(session, width, height, tiles, results, reinfer):
    records, diagnostics = _records(width, height, tiles, results)
    # Polygon overlap and tile provenance; bbox contact alone is never evidence.
    groups = []
    unseen = set(range(len(records)))
    while unseen:
        group = {min(unseen)}
        unseen -= group
        while True:
            linked = {j for j in unseen if any(
                _linked(records[i], records[j], tiles)
                for i in group)}
            if not linked:
                break
            group |= linked
            unseen -= linked
        groups.append([records[i] for i in sorted(group)])
    decisions = []
    fallbacks = {}
    for group in groups:
        sources = sorted(s for r in group for s in r['sources'])
        tids = sorted({t for r in group for t in r['tile_ids']})
        best = sorted(group, key=lambda r: (r['clipped'], -r['score'], -r['g'].area, r['sources']))[0]
        complete = not best['clipped']
        # Require every member to agree with the selected complete roof.
        confirmed = complete and all(
            (best['g'].intersection(r['g']).area / r['g'].area >= .95 if r['clipped'] else
             best['g'].intersection(r['g']).area / best['g'].union(r['g']).area >= .8)
            for r in group)
        method = 'single' if len(group) == 1 else 'quality_selection'
        # A cross-tile chain with two separate detections from one tile
        # can bridge adjacent roofs. Do not automatically collapse it.
        repeated_tile = len(tids) != len(group)
        same_tile_ambiguity = any(
            a['tile_ids'] == b['tile_ids'] and
            a['g'].intersection(b['g']).area < .98 * min(a['g'].area, b['g'].area)
            for i, a in enumerate(group) for b in group[i+1:])
        if same_tile_ambiguity:
            decisions.append((group, best, sources, tids, method, False))
            diagnostics.append({'reason': 'multiple_detections_in_tile', 'sources': sources})
            continue
        if repeated_tile:
            # Nested same-tile hypotheses are not independent corroboration.
            confirmed = False
        if not confirmed:
            union = unary_union([r['g'] for r in group])
            x0, y0, x1, y1 = union.bounds
            attempts = []
            seen_rois = set()
            # A fragment's bounds do not establish the full building extent.
            # Retry with increasing original-image context instead of treating
            # one crop/zero detection as a definitive answer.
            for scale in (.5, 1.0, 2.0):
                pad = max(16, math.ceil(max(x1-x0, y1-y0) * scale))
                roi = (max(0, math.floor(x0)-pad), max(0, math.floor(y0)-pad),
                       min(width, math.ceil(x1)+pad), min(height, math.ceil(y1)+pad))
                if roi in seen_rois:
                    continue
                seen_rois.add(roi)
                try:
                    predictions = list(reinfer(roi))
                except ReinferenceUnavailable as exc:
                    attempts.append({'roi': list(roi), 'reason': str(exc)})
                    break
                except Exception:
                    attempts.append({'roi': list(roi), 'reason': 'reinference_exception'})
                    continue
                candidates = []
                rejected = []
                for p in predictions:
                    pts = [[x+roi[0], y+roi[1]] for x,y in p.points]
                    g = Polygon(pts)
                    reason = None
                    if not g.is_valid or g.area <= 0:
                        reason = 'invalid_geometry'
                    elif g.intersection(union).area / union.area < .95:
                        reason = 'insufficient_source_coverage'
                    elif any((roi[0]>0 and x<=roi[0]+2) or (roi[1]>0 and y<=roi[1]+2) or
                             (roi[2]<width and x>=roi[2]-2) or (roi[3]<height and y>=roi[3]-2) for x,y in pts):
                        reason = 'roi_boundary_truncation'
                    elif any(g.intersection(r['g']).area / r['g'].area > .1
                             for r in records if r not in group):
                        reason = 'overlaps_external_detection'
                    # Large recovery is allowed for edge fragments, but still
                    # requires source coverage and no neighboring detection.
                    elif g.area > union.area * (8 if any(r['clipped'] for r in group) else 2):
                        reason = 'unsupported_area_growth'
                    if reason:
                        rejected.append(reason)
                        continue
                    candidates.append(dict(g=g, points=pts, score=p.score, score_cls=p.score_cls))
                if len(candidates) == 1:
                    best = candidates[0]
                    confirmed = True
                    method = 'original_roi_reinference'
                    break
                attempts.append({'roi': list(roi), 'reason':
                                 'zero_predictions' if not predictions else
                                 'multiple_valid_candidates' if len(candidates)>1 else 'validation_rejected',
                                 'rejected': sorted(set(rejected))})
            if not confirmed:
                # Fail closed on competing detections or interrupted inference.
                eligible = all(
                    a['reason'] in {'zero_predictions', 'validation_rejected'}
                    and set(a.get('rejected', ())) <= {
                        'invalid_geometry', 'insufficient_source_coverage'}
                    for a in attempts)
                evidence = _cut_edge_evidence(group, records, tiles, width, height) if eligible else None
                if evidence:
                    best, measurements = evidence
                    confirmed = True
                    method = 'cut_edge_quality_selection'
                    fallbacks[len(decisions)] = dict(
                        reason='cut_edge_quality_selection', sources=sources,
                        evidence=measurements, attempts=attempts)
                else:
                    diagnostics.append({'reason': 'reinference_failed_or_ambiguous',
                                        'sources': sources, 'roi': list(roi), 'attempts': attempts})
        decisions.append((group, best, sources, tids, method, confirmed))

    # Independently expanded crops can overlap in empty space between their
    # sources. Resolve conflicts against all proposals before publishing any.
    conflicting = set()
    recovered = [i for i, (_, _, _, _, method, confirmed) in enumerate(decisions)
                 if confirmed and method == 'original_roi_reinference']
    for pos, i in enumerate(recovered):
        _, a, a_sources, _, _, _ = decisions[i]
        for j in recovered[pos+1:]:
            _, b, b_sources, _, _, _ = decisions[j]
            if a['g'].intersection(b['g']).area > .1 * min(a['g'].area, b['g'].area):
                conflicting.update((i, j))
                diagnostics.append({'reason': 'conflicting_reinference',
                                    'sources': sorted(a_sources + b_sources)})
    for i, diagnostic in fallbacks.items():
        _, selected, sources, _, _, _ = decisions[i]
        conflicts = [
            other_sources for j, (_, other, other_sources, _, _, confirmed) in enumerate(decisions)
            if i != j and confirmed and selected['g'].intersection(other['g']).area > 0
        ]
        if conflicts:
            conflicting.add(i)
            diagnostic.update(reason='cut_edge_candidate_conflict', conflicting_sources=conflicts)
        diagnostics.append(diagnostic)
    output = []
    for i, (group, best, sources, tids, method, confirmed) in enumerate(decisions):
        if confirmed and i not in conflicting:
            output.append(_polygon(session, best, sources, tids, method, True))
        else:
            output.extend(_pending(session, group))
    return sorted(output, key=lambda p: p['id']), diagnostics

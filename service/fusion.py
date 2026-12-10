"""Deterministic, conservative server-side polygon reconciliation."""
import hashlib
import json
import math
from itertools import combinations
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import linemerge, unary_union
from shapely.validation import explain_validity

from .config import DEFAULT_BATCH_SMALLER_COVERAGE
from .batch_diagnostics import point_evidence

FUSION_BUILD = "overlap-roi-recovery-v1"

def stable_id(session, sources):
    return 'building_' + hashlib.sha256(json.dumps([session, sorted(sources)], separators=(',', ':')).encode()).hexdigest()[:24]


class ReinferenceUnavailable(Exception):
    """A crop could not be evaluated within the batch's execution limits."""


def _validated_geometry(points):
    """Remove only redundant consecutive and closing vertices."""
    original = Polygon(points)
    normalized = []
    for point in points:
        if not normalized or point != normalized[-1]:
            normalized.append(point)
    if len(normalized) > 1 and normalized[0] == normalized[-1]:
        normalized.pop()
    if len(normalized) < 3:
        return points, original, None
    candidate = Polygon(normalized)
    if (normalized != points and candidate.is_valid and candidate.area > 0
            and original.area == candidate.area
            and original.boundary.equals(candidate.boundary)
            and original.geom_type == candidate.geom_type
            and len(original.interiors) == len(candidate.interiors)):
        return normalized, candidate, dict(removed_vertices=len(points)-len(normalized),
                                           area_delta=0, boundary_delta=0, components=1)
    return points, original, None


def _records(width, height, tiles, results, audit=None):
    records = []
    diagnostics = []
    for tid in sorted(results):
        t = tiles[tid]
        seen = {}
        for p in sorted(results[tid], key=lambda p: (p.id, p.points, p.score, p.score_cls)):
            signature = (p.points, p.score, p.score_cls)
            source = tid + '/' + p.id
            if p.id in seen:
                if audit:
                    evidence = point_evidence([[x+t.x, y+t.y] for x, y in p.points])
                    audit("source_duplicate", stage="prefusion", tile_id=tid, polygon_id=p.id,
                          source=source, action="filter",
                          reason="conflicting_source_result" if seen[p.id] != signature else "duplicate_source_result",
                          original_bbox_xyxy=evidence["bbox_xyxy"], **evidence,
                          coordinate_space="original_image_pixel")
                if seen[p.id] != signature:
                    diagnostics.append(dict(reason='conflicting_source_result',
                                            sources=[tid + '/' + p.id]))
                continue
            seen[p.id] = signature
            points = [[x + t.x, y + t.y] for x, y in p.points]
            original_points = points
            points, g, normalization = _validated_geometry(points)
            if audit:
                evidence = point_evidence(original_points)
                area = g.area
                validity = explain_validity(g)
                valid = g.is_valid and area > 0
                audit("tile_geometry", source=source, tile_id=tid, polygon_id=p.id,
                      stage="prefusion", action="retain" if valid else "filter",
                      geometry_valid=valid, validity=validity,
                      raw_validity=explain_validity(Polygon(original_points)) if normalization else validity,
                      area=area if math.isfinite(area) else None, zero_area=area == 0,
                      raw_area=Polygon(original_points).area if normalization else
                      (area if math.isfinite(area) else None),
                      normalized_point_count=len(points), original_bbox_xyxy=evidence["bbox_xyxy"],
                      normalized_points=points if normalization else None,
                      input_bbox_xyxy=point_evidence(p.points)["bbox_xyxy"], **evidence,
                      score=p.score, score_cls=p.score_cls,
                      coordinate_space="original_image_pixel",
                      tile_extent=[t.x, t.y, t.x+t.width, t.y+t.height],
                      reason="redundant_vertices" if normalization else
                      ("valid_geometry" if valid else "invalid_geometry"),
                      normalization=normalization)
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
                                tile_box=box(t.x, t.y, t.x+t.width, t.y+t.height),
                                sources=[source], tile_ids=[tid], clipped=clipped))
    return records, diagnostics


def _polygon(session, record, sources, tile_ids, method, confirmed):
    x0, y0, x1, y1 = record['g'].bounds
    return dict(id=stable_id(session, sources), points=record['points'],
                bbox_xywh=[x0, y0, x1-x0, y1-y0],
                score=record['score'], score_cls=record['score_cls'],
                tile_ids=tile_ids, original_polygon_ids=sources,
                fusion_method=method,
                review_status='confirmed' if confirmed else 'pending_review')


def _pending(session, group):
    return [_polygon(session, r, r['sources'], r['tile_ids'], 'unresolved', False)
            for r in group]


def pending_snapshot(session, width, height, tiles, results, audit=None):
    records, diagnostics = _records(width, height, tiles, results, audit)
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


def _linked(a, b, tiles, width, height):
    ta, tb = a['tile_ids'][0], b['tile_ids'][0]
    ga, gb = a['g'], b['g']
    if ta == tb:
        # The model can produce a roof and a nested fragment in one tile.
        # Containment is candidate evidence only; require crop verification.
        return ga.intersection(gb).area >= .98 * min(ga.area, gb.area)
    if not a['tile_box'].intersects(b['tile_box']):
        return False
    shared = ga.intersection(gb).area
    if shared >= .5 * min(ga.area, gb.area):
        return True
    if not (a['clipped'] or b['clipped']):
        return False
    if ga.distance(gb) > 1:
        return False
    seam = _shared_seam(tiles[ta], tiles[tb])
    # Fragments from adjacent tiles must meet along an actual shared edge.
    # A point contact or a near miss elsewhere is insufficient.
    if seam is not None and a['clipped'] and b['clipped'] and ga.distance(gb) <= 1:
        return seam.intersection(ga.buffer(.5)).intersection(gb.buffer(.5)).length >= 2
    if shared:
        return bool(_stitch_pair(a, b, _internal_cuts(a, tiles[ta], width, height),
                                 _internal_cuts(b, tiles[tb], width, height)))
    return False


def _tile_edges(tile, width, height):
    left, top = tile.x, tile.y
    right, bottom = left + tile.width, top + tile.height
    return [
        ('left', left > 0, [(left, top), (left, bottom)], 0, left, -1),
        ('top', top > 0, [(left, top), (right, top)], 1, top, -1),
        ('right', right < width, [(right, top), (right, bottom)], 0, right, 1),
        ('bottom', bottom < height, [(left, bottom), (right, bottom)], 1, bottom, 1),
    ]


def _cut_trace(polygon, axis, coordinate, edge, tolerance=.5):
    """Project one continuous boundary run from the subpixel band onto its edge."""
    points = list(polygon.exterior.coords)
    segments = []
    for a, b in zip(points, points[1:]):
        offsets = abs(a[axis] - coordinate), abs(b[axis] - coordinate)
        along = 1 - axis
        length = abs(a[along] - b[along])
        if max(offsets) <= tolerance and length > 0 and abs(a[axis] - b[axis]) <= .1 * length:
            projected = [list(a), list(b)]
            projected[0][axis] = projected[1][axis] = coordinate
            segments.append(LineString(projected))
    if not segments:
        return None
    trace = unary_union(segments).intersection(edge)
    if trace.geom_type == 'MultiLineString':
        trace = linemerge(trace)
    return trace if trace.geom_type == 'LineString' and trace.length >= 2 else None


def _has_outer_cut(geometry, width, height):
    return any(_cut_trace(geometry, axis, coordinate, LineString(endpoints)) is not None
               for axis, coordinate, endpoints in (
                   (0, 0, [(0, 0), (0, height)]),
                   (1, 0, [(0, 0), (width, 0)]),
                   (0, width, [(width, 0), (width, height)]),
                   (1, height, [(0, height), (width, height)])))


def _internal_cuts(record, tile, width, height, tolerance=.5):
    cuts = {}
    for name, internal, endpoints, axis, coordinate, direction in _tile_edges(tile, width, height):
        if internal:
            trace = _cut_trace(record['g'], axis, coordinate, LineString(endpoints), tolerance)
            if trace is not None:
                cuts[name] = trace, axis, coordinate, direction
    return cuts


def _seam_profile_agrees(a, b, trace, axis, coordinate, direction):
    """Compare section endpoints one pixel into each fragment."""
    along = 1 - axis
    lo, hi = trace.bounds[along], trace.bounds[along+2]
    sections = []
    for g, offset in ((a, -direction), (b, direction)):
        ends = [[0, 0], [0, 0]]
        for pt, position in zip(ends, (lo-3, hi+3)):
            pt[axis], pt[along] = coordinate+offset, position
        section = g.intersection(LineString(ends))
        if section.geom_type != 'LineString' or section.length < .8 * trace.length:
            return False
        sections.append((section.bounds[along], section.bounds[along+2]))
    # The mean of opposite samples estimates the continuation at the seam.
    return all(abs((x+y)/2 - end) <= 1 for x, y, end in zip(*sections, (lo, hi)))


def _stitch_pair(a, b, cuts_a, cuts_b):
    ga, gb = a['g'], b['g']
    common = a['tile_box'].intersection(b['tile_box'])
    if common.area > 0:
        va, vb = ga.intersection(common), gb.intersection(common)
        shared = va.intersection(vb).area
        visible_area = va.union(vb).area
        iou = shared / visible_area if visible_area else 0
        coverage = min(shared / va.area, shared / vb.area) if va.area and vb.area else 0
        matches = []
        compatible = iou >= .9 or (coverage >= .9 and
                       va.boundary.hausdorff_distance(vb.boundary) <= 2)
        if compatible and shared >= 4:
            for first, partner in ((cuts_a, gb), (cuts_b, ga)):
                if any(partner.intersection(trace).length >= .98 * trace.length
                       and partner.bounds[axis] < value < partner.bounds[axis+2]
                       and trace.difference(partner.boundary).length >= .9 * trace.length
                       for trace, axis, value, _ in first.values()):
                    matches.append(True)
        if matches:
            return dict(kind='overlap_continuation', common_iou=iou, shared_area=shared,
                        common_min_coverage=coverage, continuing_directions=len(matches))
        # Comparable observations which do not agree must not be linked
        # indirectly through a third tile.
        return False if visible_area and not compatible else None
    if common.geom_type == 'LineString' and common.length >= 2:
        for ta, axis, value, direction in cuts_a.values():
            for tb, bx, bv, bd in cuts_b.values():
                if (axis, value, direction) != (bx, bv, -bd):
                    continue
                match = ta.intersection(tb).intersection(common)
                if (match.geom_type == 'LineString' and match.length >= 2
                        and match.length >= .95 * max(ta.length, tb.length)
                        and _seam_profile_agrees(ga, gb, match, axis, value, direction)):
                    return dict(kind='shared_seam', trace=list(match.coords),
                                shared_length=match.length)
    return None


def _canonical_ring(polygon):
    points = [list(p) for p in list(orient(polygon, sign=1).exterior.coords)[:-1]]
    first = min(range(len(points)), key=points.__getitem__)
    return points[first:] + points[:first]


def _stitch(group, records, tiles, width, height):
    """Return one lossless exterior or a reason to use the existing fallback."""
    if len(group) < 2:
        return None, dict(reason='single_observation')
    if len({r['tile_ids'][0] for r in group}) != len(group):
        return None, dict(reason='repeated_tile_needs_identity_check')
    cuts = [_internal_cuts(r, tiles[r['tile_ids'][0]], width, height) for r in group]
    if not any(cuts):
        return None, dict(reason='no_internal_cut_evidence')
    connected = {i: set() for i in range(len(group))}
    evidence = []
    inconsistent = False
    for i, j in combinations(range(len(group)), 2):
        match = _stitch_pair(group[i], group[j], cuts[i], cuts[j])
        if match is False:
            inconsistent = True
            continue
        if match:
            evidence.append(dict(match, sources=sorted(group[i]['sources']+group[j]['sources'])))
            connected[i].add(j)
            connected[j].add(i)
    if inconsistent:
        return None, dict(reason='inconsistent_overlap', matches=evidence)
    component, todo = {0}, [0]
    while todo:
        for neighbor in connected[todo.pop()] - component:
            component.add(neighbor)
            todo.append(neighbor)
    if len(component) != len(group):
        return None, dict(reason='unverified_seam_links', matches=evidence)
    # Partners which cannot corroborate each other may use different
    # edges of the same fragment, but may not compete for the same edge.
    for i, neighbors in connected.items():
        for j, k in combinations(sorted(neighbors), 2):
            if k in connected[j]:
                continue
            if any(trace.intersection(group[j]['g']).length > 0
                   and trace.intersection(group[k]['g']).length > 0
                   for trace, _, _, _ in cuts[i].values()):
                return None, dict(reason='competing_seam_matches', matches=evidence)
    merged = unary_union([r['g'] for r in group])
    for condition, reason in (
        (merged.geom_type != 'Polygon', 'union_has_multiple_components'),
        (not merged.is_valid or merged.area <= 0, 'invalid_union_geometry'),
        (not box(0, 0, width, height).covers(merged), 'union_outside_image'),
        (any(r['g'].difference(merged).area > 1e-8 for r in group), 'union_lost_source_area'),
    ):
        if condition:
            return None, dict(reason=reason, matches=evidence)
    if merged.interiors:
        return None, dict(reason='union_has_unrepresentable_holes', matches=evidence)
    # Evaluate the original boundary near the trace, including subpixel
    # evidence projections. Tolerance is used for measurement only.
    if any(trace.intersection(merged.boundary.buffer(.5)).length >= max(2, .1 * trace.length)
           for cut in cuts for trace, _, _, _ in cut.values()):
        return None, dict(reason='union_has_unresolved_cut', matches=evidence)
    if any(r['g'].intersection(merged).area > 0 for r in records
           if all(r is not member for member in group)):
        return None, dict(reason='union_has_external_competitor', matches=evidence)
    representative = min(group, key=lambda r: (-r['score'], r['sources']))
    return dict(g=merged, points=_canonical_ring(merged), score=representative['score'],
                score_cls=representative['score_cls']), dict(
        reason='polygon_union', matches=evidence,
        score_source=representative['sources'][0],
        source_scores=[dict(source=r['sources'][0], score=r['score'], score_cls=r['score_cls'])
                       for r in group])


def _cut_edge_pair(full, fragment, tiles, width, height, corroborators=()):
    tile = tiles[fragment['tile_ids'][0]]
    left, top = tile.x, tile.y
    right, bottom = left + tile.width, top + tile.height
    roof, partial = full['g'], fragment['g']
    edges = _tile_edges(tile, width, height)
    contacts = []
    for name, internal, endpoints, axis, coordinate, _ in edges:
        if not internal:
            continue
        trace = _cut_trace(partial, axis, coordinate, LineString(endpoints))
        if trace is not None:
            contacts.append((name, trace, axis, LineString(endpoints)))
    if len(contacts) != 1:
        return None
    name, trace, cut_axis, cut_edge = contacts[0]
    # The selected roof must cross only the evidenced edge of the fragment tile.
    extensions = {side: direction * (roof.bounds[axis + (2 if direction > 0 else 0)]
                                    - coordinate)
                  for side, _, _, axis, coordinate, direction in edges}
    if extensions[name] < 2 or any(extra > 0 for side, extra in extensions.items() if side != name):
        return None
    full_tile = tiles[full['tile_ids'][0]]
    margin = max(2, min(16, min(full_tile.width, full_tile.height) * .02))
    orthogonal_support = []
    for side, internal, endpoints, axis, coordinate, _ in _tile_edges(full_tile, width, height):
        if internal:
            edge = LineString(endpoints)
            clearance = roof.distance(edge)
            if axis == cut_axis and clearance <= margin:
                return None
            if axis != cut_axis and clearance <= 2:
                if clearance <= .5 or _cut_trace(roof, axis, coordinate, edge) is not None:
                    return None
                # With three or more distinct tiles, a fragment may confirm
                # continuity across this orthogonal edge. Every fragment
                # must still independently pass the cut and overlap checks.
                if not corroborators:
                    return None
                supporting = [
                    r['sources'][0] for r in [fragment, *corroborators]
                    if r['g'].crosses(edge)
                    and r['g'].intersection(roof).intersection(edge.buffer(2)).area >= 2
                ]
                if not supporting:
                    return None
                orthogonal_support.append(dict(edge=side, clearance=clearance,
                                               sources=sorted(supporting)))
    visible = roof.intersection(box(left, top, right, bottom))
    shared = visible.intersection(partial).area
    coverage = shared / partial.area
    visible_iou = shared / visible.union(partial).area
    cut_overlap = roof.intersection(trace).length
    outside_fraction = 1 - visible.area / roof.area
    if (coverage < .9 or visible_iou < .85 or cut_overlap < 2
            or cut_overlap < .9 * trace.length or outside_fraction < .1):
        return None
    evidence = dict(edge=name, fragment_coverage=coverage, visible_iou=visible_iou,
                      cut_length=trace.length, cut_overlap=cut_overlap,
                      cut_edge_gap=partial.distance(cut_edge),
                      cut_trace_tolerance=.5,
                      roof_fraction_outside_tile=outside_fraction,
                      retained_source=full['sources'][0])
    if orthogonal_support:
        evidence['orthogonal_support'] = orthogonal_support
    return evidence


def _cut_edge_evidence(group, records, tiles, width, height):
    if len(group) < 2 or len({r['tile_ids'][0] for r in group}) != len(group):
        return None
    matches = []
    for full in group:
        fragments = sorted((r for r in group if r is not full), key=lambda r: r['sources'])
        measurements = []
        for fragment in fragments:
            evidence = _cut_edge_pair(
                full, fragment, tiles, width, height,
                corroborators=[r for r in fragments if r is not fragment])
            if evidence is None:
                break
            measurements.append(dict(evidence, fragment_source=fragment['sources'][0]))
        else:
            evidence = measurements[0] if len(measurements) == 1 else dict(
                retained_source=full['sources'][0], fragments=measurements)
            matches.append((full, evidence))
    if len(matches) != 1:
        return None
    footprint = unary_union([r['g'] for r in group])
    if any(r['g'].distance(footprint) <= 2 for r in records
           if all(r is not member for member in group)):
        return None
    return matches[0]


def _duplicate_representative(group, records):
    """Prove agreement directly between every pair, without transitive links."""
    if len(group) < 2 or len({r['tile_ids'][0] for r in group}) != len(group):
        return None
    pairs = [(a, b, a['g'].intersection(b['g']).area / a['g'].union(b['g']).area)
             for i, a in enumerate(group) for b in group[i+1:]]
    minimum_iou = min(iou for _, _, iou in pairs)
    if minimum_iou < .90:
        return None
    # Use actual intersection to detect external competitors. A close,
    # disjoint neighbor (as at G33) remains independently visible.
    if any(r['g'].intersection(g['g']).area >= .05 * min(r['g'].area, g['g'].area)
           for r in records if all(r is not member for member in group) for g in group):
        return None
    supports = {r['sources'][0]: [] for r in group}
    for a, b, iou in pairs:
        supports[a['sources'][0]].append(iou)
        supports[b['sources'][0]].append(iou)
    best = min(group, key=lambda r: (
        r['clipped'], -min(supports[r['sources'][0]]), -r['score'], r['sources']))
    return best, minimum_iou


def _overlap_evidence(a, b):
    shared = a.intersection(b).area
    return dict(representative_area=a.area, candidate_area=b.area, intersection_area=shared,
                representative_coverage=shared/a.area, candidate_coverage=shared/b.area,
                smaller_coverage=shared/min(a.area, b.area),
                iou=shared/(a.area+b.area-shared))


def _complete_fragment_pair(full, part, tiles, width, height, tolerance, min_coverage):
    roof, fragment = full['g'], part['g']
    overlap = _overlap_evidence(roof, fragment)
    if overlap['smaller_coverage'] < min_coverage:
        return None
    if full['tile_ids'] == part['tile_ids']:
        distance = roof.boundary.hausdorff_distance(fragment.boundary)
        if overlap['iou'] >= .95 and distance <= tolerance:
            return dict(overlap, kind='same_tile_duplicate', boundary_error_px=distance)
    if full['tile_box'].intersection(part['tile_box']).area == 0:
        return None
    visible = roof.intersection(part['tile_box'])
    if visible.geom_type != 'Polygon' or visible.area < 16 or roof.area <= fragment.area:
        return None
    shared = visible.intersection(fragment).area
    boundary_error = visible.boundary.hausdorff_distance(fragment.boundary)
    if shared < 16 or shared < min_coverage * fragment.area:
        return None
    tile = tiles[part['tile_ids'][0]]
    cuts = []
    for name, internal, endpoints, axis, coordinate, direction in _tile_edges(tile, width, height):
        if not internal:
            continue
        edge = LineString(endpoints)
        trace = _cut_trace(fragment, axis, coordinate, edge, tolerance)
        if trace is None:
            continue
        extension = direction * (roof.bounds[axis + (2 if direction > 0 else 0)] - coordinate)
        supported = roof.intersection(trace).length
        if extension >= 2 and supported >= .9 * trace.length:
            cuts.append(dict(edge=name, length=trace.length, supported_length=supported))
    # The maximum error is useful evidence, but an isolated short spike
    # must not override agreement along the rest of the visible perimeter.
    visible_support = min(
        visible.boundary.intersection(fragment.boundary.buffer(tolerance)).length / visible.length,
        fragment.boundary.intersection(visible.boundary.buffer(tolerance)).length / fragment.length)
    if not (cuts and roof.area - visible.area >= 16 and
            (boundary_error <= tolerance or visible_support >= .9)):
        # Without a cut, demand a nearly nested fragment that reuses the
        # parent's exterior. Interior roofs and attached wings lack this
        # level of shared perimeter (for example the saved G48 case).
        perimeter_support = fragment.boundary.intersection(
            roof.boundary.buffer(tolerance)).length / fragment.length
        if (overlap['candidate_coverage'] < .98 or perimeter_support < .85
                or fragment.difference(roof.buffer(tolerance)).area > 1e-8):
            return None
        return dict(overlap, kind='visible_fragment', relation='shared_exterior_containment',
                    perimeter_support=perimeter_support, tolerance_px=tolerance, cuts=cuts)
    return dict(overlap, kind='visible_fragment', relation='tile_cut_containment', visible_area=visible.area,
                fragment_coverage=shared / fragment.area,
                visible_iou=shared / visible.union(fragment).area,
                boundary_error_px=boundary_error, visible_boundary_support=visible_support,
                tolerance_px=tolerance, cuts=cuts)


def _select_complete(group, records, tiles, width, height, tolerance, min_coverage):
    complete = [r for r in group if not r['clipped'] and not _has_outer_cut(r['g'], width, height)]
    if not complete:
        return None, 'no_complete_candidate'
    matches = []
    ambiguous_bridge = any(
        left['g'].intersection(right['g']).area == 0
        and envelope['g'].intersection(left['g']).area >= min_coverage * left['g'].area
        and envelope['g'].intersection(right['g']).area >= min_coverage * right['g'].area
        and envelope['g'].area > max(left['g'].area, right['g'].area)
        for envelope in complete
        for left, right in combinations([r for r in group if r is not envelope], 2))
    for roof in complete:
        evidence = []
        for other in group:
            if other is roof:
                continue
            item = _complete_fragment_pair(roof, other, tiles, width, height, tolerance, min_coverage)
            if not item:
                iou = roof['g'].intersection(other['g']).area / roof['g'].union(other['g']).area
                distance = roof['g'].boundary.hausdorff_distance(other['g'].boundary)
                if (any(other is r for r in complete) and iou >= .8 and distance <= tolerance
                        and roof['tile_box'].intersection(other['tile_box']).area > 0):
                    item = dict(_overlap_evidence(roof['g'], other['g']),
                                kind='complete_duplicate', boundary_error_px=distance)
            if not item:
                break
            evidence.append(dict(item, source=other['sources'][0],
                                 candidate_tile_extent=list(other['tile_box'].bounds),
                                 candidate_near_internal_edge=other['clipped']))
        else:
            unsupported_fragments = [
                other for other in group for item in evidence
                if other['sources'][0] == item['source']
                and item.get('relation') == 'shared_exterior_containment'
            ]
            if any(other is not roof and other is not fragment
                   and fragment['g'].intersection(other['g']).area == 0
                   for fragment in unsupported_fragments for other in group):
                ambiguous_bridge = True
                continue
            if any(r['g'].intersection(roof['g']).area >= .5 * r['g'].area
                   for r in records if all(r is not member for member in group)):
                continue
            matches.append((roof, evidence))
    if not matches:
        return None, ('disjoint_containment_competitors' if ambiguous_bridge
                      else 'source_geometry_or_neighbor_conflict')
    # Every complete alternative must agree directly with every other
    # complete alternative, even when a third contour overlaps them both.
    for (a, _), (b, _) in combinations(matches, 2):
        iou = a['g'].intersection(b['g']).area / a['g'].union(b['g']).area
        if iou < .8 or a['g'].boundary.hausdorff_distance(b['g'].boundary) > tolerance:
            return None, 'competing_complete_candidates'
    return min(matches, key=lambda pair: (
        sum(e.get('boundary_error_px', 0) for e in pair[1]),
        -pair[0]['score'], pair[0]['sources'])), None


def reconcile_evidence(session, width, height, tiles, results, reinfer, audit=None,
              boundary_tolerance=3., path_stats=None, smaller_coverage=DEFAULT_BATCH_SMALLER_COVERAGE):
    records, diagnostics = _records(width, height, tiles, results, audit)
    conflicted_sources = {src for d in diagnostics if d['reason'] == 'conflicting_source_result'
                          for src in d['sources']}
    # Polygon overlap and tile provenance; bbox contact alone is never evidence.
    groups = []
    unseen = set(range(len(records)))
    while unseen:
        group = {min(unseen)}
        unseen -= group
        while True:
            linked = {j for j in unseen if any(
                _linked(records[i], records[j], tiles, width, height)
                for i in group)}
            if not linked:
                break
            group |= linked
            unseen -= linked
        groups.append([records[i] for i in sorted(group)])
    decisions = []
    fallbacks = {}
    review_representatives = {}
    image_boundary = box(0, 0, width, height).boundary
    recorded_paths = set()

    def decision(path, status, reason, sources, evidence=None):
        if path_stats is not None:
            counts = path_stats.setdefault(path, dict(candidates=0, attempted=0, accepted=0, reasons={}))
            key = path, tuple(sources)
            counts['candidates'] += key not in recorded_paths
            recorded_paths.add(key)
            counts['attempted'] += status != 'skipped'
            counts['accepted'] += status == 'accepted'
            counts['reasons'][reason] = counts['reasons'].get(reason, 0) + 1
        if audit:
            audit('fusion_path', path=path, status=status, reason=reason,
                  sources=sources, evidence=evidence)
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
        method = 'single' if len(group) == 1 else 'duplicate_selection'
        outer_sources = sorted(r['sources'][0] for r in group
                               if _has_outer_cut(r['g'], width, height))
        if outer_sources:
            diagnostics.append(dict(reason='original_image_boundary_evidence', sources=sources,
                                    boundary_sources=outer_sources))
        # A cross-tile chain with two separate detections from one tile
        # can bridge adjacent roofs. Do not automatically collapse it.
        repeated_tile = len(tids) != len(group)
        same_tile_ambiguity = any(
            a['tile_ids'] == b['tile_ids'] and
            a['g'].intersection(b['g']).area < .98 * min(a['g'].area, b['g'].area)
            for i, a in enumerate(group) for b in group[i+1:])
        if same_tile_ambiguity:
            for path in ('duplicate_selection', 'complete_fragment', 'polygon_union'):
                decision(path, 'skipped', 'multiple_detections_in_tile', sources)
            decisions.append((group, best, sources, tids, method, False))
            diagnostics.append({'reason': 'multiple_detections_in_tile', 'sources': sources})
            continue
        if conflicted_sources.intersection(sources):
            for path in ('duplicate_selection', 'complete_fragment', 'polygon_union'):
                decision(path, 'skipped', 'conflicting_source_result', sources)
            decisions.append((group, best, sources, tids, method, False))
            continue
        if len(group) > 1 and not outer_sources:
            selected, reason = _select_complete(group, records, tiles, width, height,
                                                boundary_tolerance, smaller_coverage)
            if selected:
                winner, evidence = selected
                path = ('complete_fragment' if any(e['kind'] == 'visible_fragment' for e in evidence)
                        else 'duplicate_selection')
                decision(path, 'accepted', 'all_sources_agree', sources, evidence)
                decision('duplicate_selection' if path == 'complete_fragment' else 'complete_fragment',
                         'skipped', 'other_selection_path_accepted', sources)
                decision('polygon_union', 'skipped', 'complete_outline_selected', sources)
                removed = [src for src in sources if src != winner['sources'][0]]
                if path == 'complete_fragment':
                    diagnostics.append(dict(reason='complete_fragment_selection', sources=sources,
                                            retained_source=winner['sources'][0], evidence=evidence,
                                            replaced_sources=removed,
                                            retained_near_internal_edge=winner['clipped'],
                                            retained_tile_extent=list(winner['tile_box'].bounds),
                                            smaller_coverage_threshold=smaller_coverage))
                else:
                    diagnostics.append(dict(reason='duplicate_selection', sources=sources,
                                            retained_source=winner['sources'][0],
                                            replaced_sources=removed, evidence=evidence,
                                            retained_near_internal_edge=winner['clipped'],
                                            retained_tile_extent=list(winner['tile_box'].bounds)))
                decisions.append((group, {**winner, 'points': _canonical_ring(winner['g'])},
                                  sources, tids, 'complete_fragment_selection' if
                                  path == 'complete_fragment' else path, True))
                continue
            for path in ('duplicate_selection', 'complete_fragment'):
                decision(path, 'rejected', reason, sources)
            if path_stats is not None:
                diagnostics.append(dict(reason='direct_selection_rejected', sources=sources,
                                        detail=reason, smaller_coverage_threshold=smaller_coverage))
            if reason in {'disjoint_containment_competitors', 'competing_complete_candidates'}:
                decision('polygon_union', 'skipped', reason, sources)
                diagnostics.append(dict(reason=reason, sources=sources))
                decisions.append((group, best, sources, tids, method, False))
                continue
            # A failed direct match cannot fall through to overlap-only
            # selection, which could silently consume a neighboring roof.
            confirmed = False
        if repeated_tile:
            # Nested same-tile hypotheses are not independent corroboration.
            confirmed = False
        if confirmed and _has_outer_cut(best['g'], width, height):
            # Already reconciled within the available image. A crop cannot
            # recover pixels beyond the image; do not consume the ROI budget.
            review_representatives[len(decisions)] = (best, 'original_image_boundary')
            if len(group) > 1:
                for path in ('duplicate_selection', 'complete_fragment', 'polygon_union'):
                    decision(path, 'skipped', 'image_boundary_review', sources)
            decisions.append((group, best, sources, tids, method, False))
            continue
        if confirmed and len(group) > 1:
            decision('duplicate_selection', 'accepted', 'legacy_coverage_selection', sources)
            decision('polygon_union', 'skipped', 'complete_outline_selected', sources)
        if not confirmed:
            stitched, evidence = _stitch(group, records, tiles, width, height)
            if evidence:
                decision('polygon_union', 'accepted' if stitched else
                         'skipped' if evidence['reason'] in {'single_observation',
                         'repeated_tile_needs_identity_check', 'no_internal_cut_evidence'}
                         else 'rejected', evidence['reason'], sources, evidence)
                if audit:
                    audit("seam_match", sources=sources, evidence=evidence)
                if stitched:
                    if audit:
                        audit("stitched_geometry", sources=sources, points=stitched['points'],
                              coordinate_space="original_image_pixel", evidence=evidence)
                    diagnostics.append(dict(reason='polygon_union', sources=sources, evidence=evidence))
                    decisions.append((group, stitched, sources, tids, 'polygon_union', True))
                    continue
                if (evidence['reason'] not in {'single_observation', 'repeated_tile_needs_identity_check',
                                                'no_internal_cut_evidence'}
                        and (path_stats is not None or evidence['matches'])):
                    diagnostics.append(dict(reason='polygon_union_rejected', sources=sources, evidence=evidence))
                if (evidence['reason'] in {'competing_seam_matches', 'union_has_external_competitor',
                                           'union_has_unrepresentable_holes'}
                        or (evidence['reason'] == 'inconsistent_overlap' and evidence['matches'])):
                    decisions.append((group, best, sources, tids, method, False))
                    continue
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
                    predictions = list(reinfer(roi, sources) if audit else reinfer(roi))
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
                    raw_points = pts
                    pts, g, normalization = _validated_geometry(pts)
                    reason = None
                    if not g.is_valid or g.area <= 0:
                        reason = 'invalid_geometry'
                    elif g.intersection(union).area / union.area < .95:
                        reason = 'insufficient_source_coverage'
                    elif any(g.intersection(r['g']).area < .95 * r['g'].area for r in group):
                        reason = 'insufficient_member_coverage'
                    elif any((roi[0]>0 and x<=roi[0]+2) or (roi[1]>0 and y<=roi[1]+2) or
                             (roi[2]<width and x>=roi[2]-2) or (roi[3]<height and y>=roi[3]-2) for x,y in pts):
                        reason = 'roi_boundary_truncation'
                    elif any(g.intersection(r['g']).area / r['g'].area > .1
                             for r in records if all(r is not member for member in group)):
                        reason = 'overlaps_external_detection'
                    # Large recovery is allowed for edge fragments, but still
                    # requires source coverage and no neighboring detection.
                    elif g.area > union.area * (8 if any(r['clipped'] for r in group) else 2):
                        reason = 'unsupported_area_growth'
                    if audit:
                        audit("roi_prediction", sources=sources, roi=list(roi), polygon_id=getattr(p, 'id', None),
                              roi_round=len(attempts)+1, stage="roi_validation",
                              action="filter" if reason else "retain", original_bbox_xyxy=list(g.bounds),
                              fragment_coverage=[g.intersection(r['g']).area/r['g'].area for r in group]
                              if g.is_valid and g.area > 0 else [],
                              normalized_points=pts if normalization else None,
                              points=raw_points, coordinate_space="original_image_pixel",
                              score=p.score, score_cls=p.score_cls, reason=reason,
                              geometry_validity=explain_validity(g), normalization=normalization)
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
                                 'multiple_valid_candidates' if len(candidates)>1 else
                                    'validation_rejected',
                                 'rejected': sorted(set(rejected))})
            if not confirmed:
                # Fail closed on competing detections or interrupted inference.
                eligible = all(
                    a['reason'] in {'zero_predictions', 'validation_rejected'}
                    and set(a.get('rejected', ())) <= {
                        'invalid_geometry', 'insufficient_source_coverage',
                        'insufficient_member_coverage'}
                    for a in attempts)
                evidence = _cut_edge_evidence(group, records, tiles, width, height) if eligible and not outer_sources else None
                if evidence:
                    best, measurements = evidence
                    confirmed = True
                    method = 'cut_edge_quality_selection'
                    fallbacks[len(decisions)] = dict(
                        reason='cut_edge_quality_selection', sources=sources,
                        evidence=measurements, attempts=attempts)
                else:
                    nearby_sources = sorted(r['sources'][0] for r in group
                                            if r['g'].distance(image_boundary) <= .5)
                    if nearby_sources and not outer_sources:
                        diagnostics.append(dict(reason='near_image_boundary_unverified',
                                                sources=sources,
                                                boundary_sources=nearby_sources))
                    diagnostics.append({'reason': 'reinference_failed_or_ambiguous',
                                        'sources': sources, 'roi': list(roi), 'attempts': attempts})
                    if not any(a['reason'] in {'multiple_valid_candidates', 'cancelled', 'timed_out'}
                               or 'overlaps_external_detection' in a.get('rejected', [])
                               for a in attempts):
                        duplicate = _duplicate_representative(group, records)
                        if duplicate:
                            representative, iou = duplicate
                            review_representatives[len(decisions)] = (
                                representative, 'duplicate_footprint_pending_review')
                            diagnostics.append(dict(reason='duplicate_footprint_pending_review',
                                                    sources=sources, minimum_pairwise_iou=iou,
                                                    retained_source=representative['sources'][0]))
            if audit:
                observed_attempts = attempts + ([dict(roi=list(roi), reason="validated_roi")]
                                                if method == "original_roi_reinference" else [])
                audit("roi_attempts", stage="roi_attempt", sources=sources, attempts=[
                    dict(a, round=i) for i, a in enumerate(observed_attempts, 1)])
            decision('original_roi_reinference',
                     'accepted' if method == 'original_roi_reinference' else 'rejected',
                     'validated_roi' if method == 'original_roi_reinference' else attempts[-1]['reason'],
                     sources)
        decisions.append((group, best, sources, tids, method, confirmed))

    # Independently expanded crops can overlap in empty space between their
    # sources. Resolve conflicts against all proposals before publishing any.
    conflicting = set()
    recovered = [i for i, (_, _, _, _, method, confirmed) in enumerate(decisions)
        if confirmed and method in {'original_roi_reinference', 'polygon_union'}]
    for pos, i in enumerate(recovered):
        _, a, a_sources, _, _, _ = decisions[i]
        for j in recovered[pos+1:]:
            _, b, b_sources, _, _, _ = decisions[j]
            if (a['g'].intersection(b['g']).area > .1 * min(a['g'].area, b['g'].area)
                    and (decisions[i][4] == 'original_roi_reinference'
                         or decisions[j][4] == 'original_roi_reinference')):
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
        if audit:
            audit("candidate_group", stage="fusion", sources=sources, reason=method)
        if confirmed and i not in conflicting:
            # Groups partition the raw records. Commit one representative
            # with every source; none of its fragments enter the snapshot.
            boundary_cut = _has_outer_cut(best['g'], width, height)
            if boundary_cut and method == 'polygon_union':
                diagnostics.append(dict(reason='original_image_boundary_evidence', sources=sources,
                                        boundary_sources=[
                                            r['sources'][0] for r in group
                                            if _has_outer_cut(r['g'], width, height)]))
            if boundary_cut and method == 'original_roi_reinference':
                diagnostics.append(dict(reason='roi_restored_visible_extent', sources=sources,
                                        completeness='original_image_boundary'))
            output.append(_polygon(session, best, sources, tids, method, not boundary_cut))
            if audit:
                audit("selection", stage="fusion", output_id=output[-1]["id"], sources=sources,
                      replaced_sources=(sorted(set(sources) - set(best.get("sources", [])))
                                        if len(sources) > 1 or method == "original_roi_reinference" else []))
        elif i in review_representatives:
            representative, review_method = review_representatives[i]
            output.append(_polygon(session, representative, sources, tids, review_method, False))
            if audit:
                audit("selection", stage="fusion", output_id=output[-1]["id"], sources=sources,
                      replaced_sources=sorted(set(sources) - set(representative["sources"])))
        else:
            output.extend(_pending(session, group))
    if path_stats is not None:
        for path, method in (('duplicate_selection', 'duplicate_selection'),
                             ('complete_fragment', 'complete_fragment_selection'),
                             ('polygon_union', 'polygon_union'),
                             ('original_roi_reinference', 'original_roi_reinference')):
            counts = path_stats.setdefault(path, dict(candidates=0, attempted=0, accepted=0, reasons={}))
            counts['published'] = sum(p['fusion_method'] == method for p in output)
    return sorted(output, key=lambda p: p['id']), diagnostics


def _recovery_crops(geometry, cuts, width, height):
    """Use asymmetric context across the evidenced internal tile cuts."""
    bounds = geometry.bounds
    span = max(bounds[2]-bounds[0], bounds[3]-bounds[1])
    previous = None
    for scale in (.5, 1., 2.):
        pad = max(16, math.ceil(span*scale))
        margins = [pad] * 4
        for _, axis, _, direction in cuts:
            margins[axis + (2 if direction > 0 else 0)] = 2*pad
        roi = (max(0, math.floor(bounds[0])-margins[0]),
               max(0, math.floor(bounds[1])-margins[1]),
               min(width, math.ceil(bounds[2])+margins[2]),
               min(height, math.ceil(bounds[3])+margins[3]))
        if roi != previous:
            yield roi
        previous = roi


def _continues_cuts(geometry, cuts, tolerance):
    for trace, axis, _, direction in cuts:
        # The previous cut must be inside the recovered roof, not merely
        # coincident with its boundary. Require local support on the missing side.
        support = trace.intersection(geometry).difference(geometry.boundary.buffer(.5)).length
        offset = direction * max(2., tolerance)
        beyond = translate(trace, xoff=offset if axis == 0 else 0,
                           yoff=offset if axis == 1 else 0)
        continuation = beyond.intersection(geometry).length
        # Endpoint correspondence can differ by half a pixel on each side.
        if (support < max(.5 * trace.length, .85 * trace.length - 1)
                or continuation < .75 * trace.length):
            return False
    return True


_OVERLAP_CUT_BAND_PX = 1.


def _remaining_overlap_cuts(group, tiles, width, height, geometry):
    # A resize/inverse-resize can put a straight cut just inside the edge.
    # Measure within one original-image pixel without changing any vertices.
    boundary_band = geometry.boundary.buffer(_OVERLAP_CUT_BAND_PX)
    for record in group:
        tile = tiles[record['tile_ids'][0]]
        for trace, axis, coordinate, direction in _internal_cuts(
                record, tile, width, height, _OVERLAP_CUT_BAND_PX).values():
            remaining = trace.intersection(boundary_band)
            sections = getattr(remaining, 'geoms', [remaining])
            for section in sections:
                if section.geom_type == 'LineString' and section.length >= 2:
                    yield section, axis, coordinate, direction


def _recover_overlap(item, width, height, reinfer, audit, tolerance):
    attempts = []
    sources, cuts = item['sources'], item['cuts']
    for roi in _recovery_crops(item['selected']['g'], cuts, width, height):
        attempt = dict(roi=list(roi), round=len(attempts)+1,
                       crop_size=[roi[2]-roi[0], roi[3]-roi[1]], candidates=[])
        attempts.append(attempt)
        try:
            predictions = list(reinfer(roi, sources) if audit else reinfer(roi))
        except ReinferenceUnavailable as exc:
            attempt['reason'] = str(exc)
            break
        except Exception:
            attempt['reason'] = 'reinference_exception'
            continue
        viable = []
        for p in predictions:
            points = [[x+roi[0], y+roi[1]] for x, y in p.points]
            normalized, geometry, repair = _validated_geometry(points)
            reason = None
            coverage = []
            if not geometry.is_valid or geometry.area <= 0:
                reason = 'invalid_geometry'
            elif not box(0, 0, width, height).covers(geometry) or not box(*roi).covers(geometry):
                reason = 'outside_roi_or_image'
            else:
                coverage = [geometry.intersection(r['g']).area/r['g'].area for r in item['group']]
                x0, y0, x1, y1 = geometry.bounds
                if min(coverage) < .9:
                    reason = 'insufficient_fragment_coverage'
                elif not _continues_cuts(geometry, cuts, tolerance):
                    reason = 'no_internal_cut_continuation'
                elif ((roi[0] > 0 and x0 <= roi[0]+2) or (roi[1] > 0 and y0 <= roi[1]+2)
                      or (roi[2] < width and x1 >= roi[2]-2) or (roi[3] < height and y1 >= roi[3]-2)):
                    reason = 'roi_boundary_truncation'
                elif _has_outer_cut(geometry, width, height):
                    reason = 'original_image_boundary'
            metrics = dict(polygon_id=getattr(p, 'id', None), reason=reason,
                           fragment_coverage=coverage, score=p.score, score_cls=p.score_cls)
            attempt['candidates'].append(metrics)
            if audit:
                audit('roi_prediction', sources=sources, roi=list(roi), roi_round=attempt['round'],
                      stage='roi_validation', action='filter' if reason else 'retain',
                      original_bbox_xyxy=list(geometry.bounds), validity=explain_validity(geometry),
                      normalized_points=normalized if repair else None,
                      points=points, coordinate_space='original_image_pixel', normalization=repair, **metrics)
            if reason is None:
                viable.append(dict(g=geometry, points=_canonical_ring(geometry),
                                   score=p.score, score_cls=p.score_cls))
        if len(viable) == 1:
            attempt['reason'] = 'validated_geometry'
            return viable[0], attempts
        if len(viable) > 1:
            attempt['reason'] = 'multiple_valid_candidates'
            break
        attempt['reason'] = 'validation_rejected' if predictions else 'zero_predictions'
    return None, attempts


def reconcile(session, width, height, tiles, results, reinfer, audit=None,
              boundary_tolerance=3., path_stats=None, smaller_coverage=DEFAULT_BATCH_SMALLER_COVERAGE,
              policy='overlap'):
    if policy == 'evidence':
        return reconcile_evidence(session, width, height, tiles, results, reinfer, audit,
                                  boundary_tolerance, path_stats, smaller_coverage)
    if policy != 'overlap':
        raise ValueError('Unknown batch fusion policy')
    records, diagnostics = _records(width, height, tiles, results, audit)
    unseen = set(range(len(records)))
    components = []
    while unseen:
        component = {min(unseen)}
        unseen -= component
        while True:
            linked = {j for j in unseen if any(
                records[i]['g'].intersection(records[j]['g']).area > 0
                for i in component)}
            if not linked:
                break
            component |= linked
            unseen -= linked
        group = [records[i] for i in sorted(component)]
        sources = sorted(s for r in group for s in r['sources'])
        tids = sorted({t for r in group for t in r['tile_ids']})
        complete = [r for r in group if not r['clipped']]
        selected = min(complete or group, key=lambda r: (
            -r['g'].area, -r['score'], -r['score_cls'], r['sources']))
        confirmed = True
        method = 'duplicate_selection' if complete else 'polygon_union'
        reason = None
        cuts = []
        if not complete:
            geometry = unary_union([r['g'] for r in group])
            if geometry.geom_type != 'Polygon' or not geometry.is_valid or geometry.interiors:
                reason = 'union_not_representable_as_single_ring'
                confirmed = False
                method = 'overlap_group_pending'
            else:
                selected = dict(selected, g=geometry, points=_canonical_ring(geometry))
                # A union can still be a fragment: do not label unresolved
                # source cut edges as a recovered complete building.
                cuts = list(_remaining_overlap_cuts(group, tiles, width, height, geometry))
                if cuts:
                    confirmed = False
                    reason = 'union_retains_internal_cut'
        if _has_outer_cut(selected['g'], width, height):
            confirmed = False
            reason = reason or 'original_image_boundary'
        components.append(dict(group=group, sources=sources, tids=tids, selected=selected,
                               complete=complete, method=method, confirmed=confirmed,
                               reason=reason, cuts=cuts))

    # Compute all proposals against the same frozen components. Do not let
    # an earlier proposal consume a later component before checking conflicts.
    proposals = {}
    for i, item in enumerate(components):
        if audit:
            audit("candidate_group", stage="fusion", sources=item["sources"], reason=item["method"])
        if item['cuts']:
            recovered, attempts = _recover_overlap(item, width, height, reinfer, audit,
                                                   boundary_tolerance)
            item['attempts'] = attempts
            if recovered:
                proposals[i] = recovered
            else:
                item['reason'] = attempts[-1]['reason']

    claims = {}
    conflicts = {i: set() for i in proposals}
    for i, recovered in proposals.items():
        claims[i] = set()
        roof = recovered['g']
        for j, other in enumerate(components):
            if i == j:
                continue
            overlaps = [roof.intersection(r['g']).area/r['g'].area for r in other['group']]
            if not any(v > 0 for v in overlaps):
                continue
            if (not other['complete'] and other['cuts'] and min(overlaps) >= .95
                    and _continues_cuts(roof, other['cuts'], boundary_tolerance)):
                claims[i].add(j)
            else:
                conflicts[i].add(j)
    for i, j in combinations(proposals, 2):
        if (claims[i] & claims[j] or i in claims[j] or j in claims[i]
                or proposals[i]['g'].intersection(proposals[j]['g']).area > 0):
            conflicts[i].add(j)
            conflicts[j].add(i)
    blocked = {i for i, others in conflicts.items() if others}
    absorbed = set().union(*(claims[i] for i in proposals.keys()-blocked))
    output = []
    for i, item in enumerate(components):
        if audit and 'attempts' in item:
            audit('roi_attempts', stage='roi_attempt', sources=item['sources'], attempts=item['attempts'])
        if i in absorbed:
            continue
        selected, sources, tids = item['selected'], item['sources'], item['tids']
        method, confirmed, reason = item['method'], item['confirmed'], item['reason']
        if i in blocked:
            reason = 'roi_overlaps_competing_component'
        elif i in proposals:
            selected = proposals[i]
            sources = sorted(sources + [s for j in claims[i] for s in components[j]['sources']])
            tids = sorted(set(tids).union(*(components[j]['tids'] for j in claims[i])))
            method, confirmed, reason = 'original_roi_reinference', True, None
        polygon = _polygon(session, selected, sources, tids, method, confirmed)
        output.append(polygon)
        evidence = dict(reason=reason or method, policy='overlap', sources=sources,
                        retained_source=item['selected']['sources'][0] if item['complete'] else None,
                        replaced_sources=(sorted(set(sources)-set(selected['sources'])) if item['complete']
                                          else sources if confirmed else []),
                        candidate_count=len(sources), unclipped_count=len(item['complete']),
                        selection_order='unclipped_then_area_then_confidence_then_source')
        if 'attempts' in item:
            evidence.update(attempts=item['attempts'], cut_sources=item['sources'],
                            cuts=[dict(points=list(trace.coords), axis=axis, coordinate=coord,
                                       direction=direction) for trace, axis, coord, direction in item['cuts']])
            if i in blocked:
                evidence['competing_sources'] = sorted(
                    s for j in conflicts[i] for s in components[j]['sources'])
            if confirmed:
                evidence.update(roi=item['attempts'][-1]['roi'],
                                roi_round=item['attempts'][-1]['round'],
                                score=selected['score'], score_cls=selected['score_cls'],
                                absorbed_sources=sorted(s for j in claims[i] for s in components[j]['sources']))
        if len(sources)>1 or not confirmed or 'attempts' in item:
            diagnostics.append(evidence)
        if audit:
            audit('overlap_component', **{**evidence, 'replaced_sources':
                  evidence['replaced_sources'] if len(sources)>1 or method=='original_roi_reinference' else []},
                  stage='fusion', action='absorb' if i in proposals and claims[i] and i not in blocked else None,
                  output_id=polygon['id'], points=polygon['points'])
        if path_stats is not None:
            stats=path_stats.setdefault(method, dict(candidates=0, attempted=0, accepted=0, published=0, reasons={}))
            stats['candidates']+=1
            stats['attempted']+=1
            stats['accepted']+=int(confirmed)
            stats['published']+=1
            key=reason or method
            stats['reasons'][key]=stats['reasons'].get(key,0)+1
    return sorted(output,key=lambda p:p['id']), diagnostics

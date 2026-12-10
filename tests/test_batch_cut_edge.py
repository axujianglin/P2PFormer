"""Regression for the WHU_Large cross-tile roof using saved vector geometry."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Polygon

from service.fusion import reconcile_evidence as reconcile, stable_id


@pytest.fixture
def sample():
    data = json.loads(
        Path(__file__).with_name('data').joinpath('batch_cut_edge_regression.json').read_text()
    )
    tiles = {name: SimpleNamespace(**bounds) for name, bounds in data['tiles'].items()}
    results = {}
    for record in data['polygons']:
        tid, pid = record['source'].split('/')
        tile = tiles[tid]
        results.setdefault(tid, []).append(SimpleNamespace(
            id=pid, score=record['score'], score_cls=record['score_cls'],
            points=[[x - tile.x, y - tile.y] for x, y in record['points']]))
    return data, tiles, results


def run(sample, infer):
    data, tiles, results = sample
    return reconcile(data['session_id'], **data['image'], tiles=tiles,
                     results=results, reinfer=infer)


def assert_pending(sample, output):
    data = sample[0]
    sources = {p['source'] for p in data['polygons'][:2]}
    target = [p for p in output if sources.intersection(p['original_polygon_ids'])]
    assert len(target) == 2
    assert all(p['review_status'] == 'pending_review' for p in target)


def test_saved_roof_keeps_original_geometry_and_real_neighbor(sample):
    data, tiles, results = sample
    full, partial, neighbor = data['polygons']

    def replay():
        calls = []

        def infer(roi):
            calls.append(roi)
            if len(calls) == 1:
                return []
            x, y = roi[:2]
            return [
                SimpleNamespace(points=[[1, 1], [4, 1], [4, 4]], score=.9, score_cls=.9),
                SimpleNamespace(points=[[2960-x, 1660-y], [2961-x, 1660-y],
                                        [2962-x, 1660-y]], score=.8, score_cls=.8),
            ]
        return infer

    output, diagnostics = run(sample, replay())
    reversed_results = {tid: list(reversed(results[tid])) for tid in reversed(results)}
    assert (output, diagnostics) == run((data, tiles, reversed_results), replay())
    sources = sorted([full['source'], partial['source']])
    merged = next(p for p in output if p['original_polygon_ids'] == sources)
    assert len(output) == 2
    assert merged['id'] == stable_id(data['session_id'], sources)
    assert merged['tile_ids'] == sorted(tiles)
    assert merged['points'] == full['points']
    assert merged['score'] == full['score']
    assert merged['review_status'] == 'confirmed'
    assert merged['fusion_method'] == 'cut_edge_quality_selection'
    assert next(p for p in output if p['original_polygon_ids'] == [neighbor['source']])[
        'points'] == neighbor['points']
    audit, = diagnostics
    assert audit['evidence']['fragment_coverage'] == pytest.approx(.913293)
    assert audit['evidence']['visible_iou'] == pytest.approx(.867443)
    assert audit['evidence']['cut_overlap'] == pytest.approx(73.352666)
    assert [a['reason'] for a in audit['attempts']] == [
        'zero_predictions', 'validation_rejected', 'validation_rejected']
    assert audit['attempts'][1]['rejected'] == ['insufficient_source_coverage', 'invalid_geometry']


@pytest.mark.parametrize('change', ['both_clipped', 'shift_fragment', 'competing_detection'])
def test_insufficient_or_competing_geometry_remains_pending(sample, change):
    data, tiles, results = sample
    full_tid, fragment_tid = tiles
    full, fragment = results[full_tid][0], results[fragment_tid][0]
    if change == 'both_clipped':
        t = tiles[full_tid]
        t.height = 814  # The complete hypothesis now ends inside the edge-risk band.
    elif change == 'shift_fragment':
        fragment.points = [[x + 12, y] for x, y in fragment.points]
    else:
        results[full_tid].append(SimpleNamespace(
            id='competing', score=.8, score_cls=.8,
            points=[[x + 17, y] for x, y in full.points]))
    output, diagnostics = run(sample, lambda roi: [])
    assert diagnostics
    assert_pending(sample, output)


@pytest.mark.parametrize('ambiguous', [False, True])
def test_roi_keeps_priority_and_roi_ambiguity_blocks_fallback(sample, ambiguous):
    full, partial = [Polygon(p['points']) for p in sample[0]['polygons'][:2]]
    recovered = full.union(partial).convex_hull

    def infer(roi):
        x, y = roi[:2]
        candidate = SimpleNamespace(
            points=[[px-x, py-y] for px, py in list(recovered.exterior.coords)[:-1]],
            score=.9, score_cls=.9)
        return [candidate, candidate] if ambiguous else [candidate]

    output, diagnostics = run(sample, infer)
    if ambiguous:
        assert_pending(sample, output)
        assert diagnostics[0]['attempts'][0]['reason'] == 'multiple_valid_candidates'
    else:
        assert len(output) == 2 and not diagnostics
        assert any(p['fusion_method'] == 'original_roi_reinference' for p in output)

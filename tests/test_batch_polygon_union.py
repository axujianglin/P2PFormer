import pytest
from shapely.geometry import Polygon, box
from types import SimpleNamespace

from service.fusion import reconcile, stable_id
from test_batch_fusion import rect, tile


def run(tiles, results, reinfer=lambda roi: ()):
    return reconcile('batch', 150, 100, tiles, results, reinfer)


def test_three_tiles_concave_union_conserves_coordinates_and_sources():
    tiles = {'a': tile(0, 50), 'b': tile(50, 50), 'c': tile(100, 50)}
    a, b, c = rect(20, 20, 50, 40), rect(0, 20, 50, 40), rect(0, 20, 20, 40)
    a.points = [[20, 20], [50, 20], [50, 40], [30, 40], [30, 60], [20, 60]]
    results = {'a': [a, a], 'b': [b], 'c': [c]}
    polygons, diagnostics = run(tiles, results,
                                lambda roi: pytest.fail('Verified stitching must bypass ROI'))
    assert (polygons, diagnostics) == run(tiles, dict(reversed(list(results.items()))))
    polygon, = polygons
    assert polygon['fusion_method'] == 'polygon_union'
    sources = ['a/p', 'b/p', 'c/p']
    assert polygon['id'] == stable_id('batch', sources)
    assert polygon['original_polygon_ids'] == sources
    expected = Polygon([(20, 20), (120, 20), (120, 40), (30, 40), (30, 60), (20, 60)])
    assert Polygon(polygon['points']).equals(expected)
    assert Polygon(polygon['points']).is_valid


@pytest.mark.parametrize('mode', ['gap', 'point', 'neighbor'])
def test_only_corresponding_continuations_allow_union(mode):
    tiles = {'a': tile(0, 75), 'b': tile(75, 75)}
    a = rect(45, 20, 74.75 if mode == 'gap' else 75, 40)
    b = rect(.25 if mode == 'gap' else 0, 40 if mode == 'point' else 20, 25,
             60 if mode in {'point', 'neighbor'} else 40)
    polygons, diagnostics = run(tiles, {'a': [a], 'b': [b]})
    assert len(polygons) == 2
    assert all(p['fusion_method'] == 'unresolved' for p in polygons)
    if mode == 'gap':
        assert any(d.get('evidence', {}).get('reason') == 'union_has_multiple_components'
                   for d in diagnostics)


def test_verified_roi_takes_place_of_real_gap():
    tiles = {'a': tile(0, 75), 'b': tile(75, 75)}
    polygons, diagnostics = run(
        tiles, {'a': [rect(45, 20, 74.75, 40)], 'b': [rect(.25, 20, 25, 40)]},
        lambda roi: [rect(45-roi[0], 20-roi[1], 100-roi[0], 40-roi[1])])
    polygon, = polygons
    assert polygon['fusion_method'] == 'original_roi_reinference'
    assert polygon['original_polygon_ids'] == ['a/p', 'b/p']
    assert diagnostics[0]['evidence']['reason'] == 'union_has_multiple_components'


def test_hole_is_not_silently_filled():
    roof = box(40, 20, 110, 80).difference(box(65, 40, 85, 60))
    tiles, results = {}, {}
    for name, x, y in [('a', 0, 0), ('b', 75, 0), ('c', 0, 50), ('d', 75, 50)]:
        tiles[name] = SimpleNamespace(x=x, y=y, width=75, height=50)
        part = roof.intersection(box(x, y, x+75, y+50))
        p = rect(0, 0, 1, 1)
        p.points = [[a-x, b-y] for a, b in list(part.exterior.coords)[:-1]]
        results[name] = [p]
    polygons, diagnostics = run(tiles, results,
                                lambda roi: pytest.fail('A verified courtyard must be retained'))
    assert len(polygons) == 4
    assert all(p['review_status'] == 'pending_review' for p in polygons)
    assert diagnostics[0]['evidence']['reason'] == 'union_has_unrepresentable_holes'


def test_competing_fragments_cannot_bridge_two_roofs_in_one_tile():
    tiles = {'a': tile(0, 75), 'b': tile(75, 75)}
    polygons, diagnostics = run(tiles, {
        'a': [rect(45, 20, 75, 30, 'p'), rect(45, 30, 75, 40, 'q')],
        'b': [rect(0, 20, 25, 40)]})
    assert len(polygons) == 3
    assert diagnostics[0]['reason'] == 'multiple_detections_in_tile'


def test_conflicting_source_replay_stays_pending():
    polygons, diagnostics = run({'a': tile(0, 150)}, {
        'a': [rect(20, 20, 40, 40), rect(20, 20, 45, 40)]})
    assert len(polygons) == 1
    assert polygons[0]['review_status'] == 'pending_review'
    assert diagnostics[0]['reason'] == 'conflicting_source_result'

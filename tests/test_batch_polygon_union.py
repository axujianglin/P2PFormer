import pytest
from shapely.geometry import Polygon, box
from types import SimpleNamespace

from service.fusion import reconcile_evidence as reconcile, stable_id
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


def test_complete_roof_explains_small_fragments_and_same_tile_duplicate():
    tiles = {'a': tile(0, 125), 'b': tile(85, 65), 'c': tile(90, 60)}
    full = rect(20, 20, 95, 60, 'full', .95)
    duplicate = rect(20, 20, 95, 60, 'duplicate', .8)
    results = {'a': [full, duplicate], 'b': [rect(.4, 20, 10, 60)],
               'c': [rect(.25, 20, 5, 60)]}
    stats = {}
    polygons, diagnostics = reconcile('batch', 150, 100, tiles, results,
        lambda roi: pytest.fail('The complete observation already explains all fragments'),
        path_stats=stats)
    polygon, = polygons
    assert polygon['points'] == full.points
    assert polygon['fusion_method'] == 'complete_fragment_selection'
    assert polygon['original_polygon_ids'] == ['a/duplicate', 'a/full', 'b/p', 'c/p']
    assert stats['complete_fragment']['published'] == 1
    assert len(diagnostics[0]['evidence']) == 3


def test_corner_of_four_tiles_uses_union_and_keeps_nearby_roof():
    tiles, results = {}, {}
    for name, x, y in [('a', 0, 0), ('b', 75, 0), ('c', 0, 50), ('d', 75, 50)]:
        tiles[name] = SimpleNamespace(x=x, y=y, width=75, height=50)
        bounds = box(45, 20, 100, 75).intersection(box(x, y, x+75, y+50)).bounds
        a, b, c, d = bounds
        results[name] = [rect(a-x, b-y, c-x, d-y)]
    results['a'].append(rect(20, 20, 40, 40, 'neighbor'))
    output, _ = run(tiles, results, lambda roi: pytest.fail('No ROI needed'))
    by_method = {p['fusion_method']: p for p in output}
    assert len(output) == 2
    assert Polygon(by_method['polygon_union']['points']).equals(box(45, 20, 100, 75))
    assert by_method['polygon_union']['tile_ids'] == ['a', 'b', 'c', 'd']
    assert Polygon(by_method['single']['points']).equals(box(20, 20, 40, 40))


def test_vertical_overlap_uses_manifest_and_tracks_union_path():
    tiles = {'a': SimpleNamespace(x=0, y=0, width=150, height=54),
             'b': SimpleNamespace(x=0, y=42, width=150, height=58)}
    stats = {}
    output, diagnostics = reconcile('batch', 150, 100, tiles, {
        'a': [rect(45, 20, 85, 54)], 'b': [rect(45, 0, 85, 36)]},
        lambda roi: pytest.fail('Verified overlap must bypass ROI'), path_stats=stats)
    polygon, = output
    assert Polygon(polygon['points']).equals(box(45, 20, 85, 78))
    assert stats['polygon_union']['published'] == 1
    assert diagnostics[-1]['evidence']['matches'][0]['shared_area'] == 480


def test_high_confidence_same_tile_fragment_yields_to_shared_exterior():
    tiles = {'a': tile(0, 150)}
    full = rect(20, 20, 100, 80, 'full', .6)
    full.points = [[20, 20], [50, 20], [50, 33], [80, 33], [80, 15],
                   [130, 15], [130, 85], [80, 85], [80, 37], [50, 37],
                   [50, 50], [20, 50]]
    part = rect(20, 20, 50, 50, 'part', .99)
    output, diagnostics = run(tiles, {'a': [part, full, part]},
                              lambda roi: pytest.fail('Direct containment should bypass ROI'))
    p, = output
    assert Polygon(p['points']).equals(Polygon(full.points)) and p['score'] == .6
    assert p['original_polygon_ids'] == ['a/full', 'a/part']
    match, = diagnostics[0]['evidence']
    assert match['iou'] < .25
    assert match['smaller_coverage'] == 1
    assert match['relation'] == 'shared_exterior_containment'


def test_big_observation_cannot_consume_two_disjoint_roofs():
    tiles = {name: tile(0, 150) for name in 'abc'}
    big = rect(20, 20, 130, 50)
    left, right = rect(20, 20, 40, 50), rect(110, 20, 130, 50)
    output, diagnostics = run(tiles, {'a': [left], 'b': [big], 'c': [right]},
                              lambda roi: pytest.fail('Ambiguous bridge must remain separate'))
    assert diagnostics[0]['reason'] == 'disjoint_containment_competitors'
    assert {tuple(p['original_polygon_ids']) for p in output} == {('a/p',), ('b/p',), ('c/p',)}
    assert {Polygon(p['points']).wkt for p in output} == {
        Polygon(q.points).wkt for q in (big, left, right)}

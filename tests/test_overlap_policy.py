"""Tests for the explicitly requested positive-area overlap policy."""
from types import SimpleNamespace as NS
import pytest
from service.fusion import reconcile
from service.config import ServiceSettings
from shapely.geometry import Polygon


def rect(x0,y0,x1,y1,name='p',score=.9):
    return NS(id=name,points=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],score=score,score_cls=score)


def run(results,tiles=None):
    def no_roi(*args):
        pytest.fail('A roof without a remaining internal cut must not trigger ROI inference')
    return reconcile('s',200,100,tiles or {'a':NS(x=0,y=0,width=200,height=100)},results,no_roi)


def test_default_policy_is_overlap():
    assert ServiceSettings.__dataclass_fields__['batch_fusion_policy'].default=='overlap'


def test_complete_roof_replaces_fragment_even_when_fragment_score_is_higher():
    out,_=run({'a':[rect(20,20,80,60,'full',.7),rect(20,20,30,60,'part',.99)]})
    assert len(out)==1 and Polygon(out[0]['points']).area==2400
    assert out[0]['original_polygon_ids']==['a/full','a/part']


def test_any_positive_overlap_links_including_transitive_chain():
    out,_=run({'a':[rect(10,10,30,30,'a'),rect(29.99,10,50,30,'b'),rect(49,10,70,30,'c')]})
    assert len(out)==1 and len(out[0]['original_polygon_ids'])==3


def test_edge_contact_without_area_does_not_link():
    out,_=run({'a':[rect(10,10,30,30,'a'),rect(30,10,50,30,'b')]})
    assert len(out)==2


def test_unclipped_candidate_wins_over_larger_clipped_candidate():
    tiles={'a':NS(x=0,y=0,width=80,height=100),'b':NS(x=40,y=0,width=160,height=100)}
    out,_=run({'a':[rect(10,20,80,60,'cut')],'b':[rect(10,20,30,60,'whole')]},tiles)
    assert len(out)==1 and out[0]['points'][0]==[50,20]


def test_all_clipped_fragments_union_and_remove_internal_cuts():
    tiles={'a':NS(x=0,y=0,width=80,height=100),'b':NS(x=40,y=0,width=160,height=100)}
    out,_=run({'a':[rect(20,20,80,60)],'b':[rect(0,20,70,60)]},tiles)
    assert len(out)==1 and out[0]['fusion_method']=='polygon_union'
    assert Polygon(out[0]['points']).area==3600
    assert out[0]['review_status']=='confirmed'


def test_unrecovered_single_fragment_keeps_one_pending_record():
    out, diagnostic = recover(lambda roi: [])
    assert len(out)==1 and out[0]['review_status']=='pending_review'
    assert diagnostic[0]['reason'] == 'zero_predictions'


def test_order_and_duplicate_result_idempotency():
    p,q=rect(20,20,80,60,'full'),rect(20,20,30,60,'part')
    a,_=run({'a':[p,q,p]}); b,_=run({'a':[q,p]})
    assert a==b


def recover(predict, results=None, tiles=None):
    return reconcile('s', 200, 100,
                     tiles or {'a': NS(x=0, y=0, width=80, height=100)},
                     results or {'a': [rect(60, 20, 80, 50)]}, predict)


def local(roi, bounds, name='roi'):
    x0, y0, x1, y1 = bounds
    return rect(x0-roi[0], y0-roi[1], x1-roi[0], y1-roi[1], name)


def test_remaining_union_cut_recovers_and_replaces_both_sources():
    tiles = {'a': NS(x=0, y=0, width=80, height=100),
             'b': NS(x=40, y=0, width=50, height=100)}
    results = {'a': [rect(20, 20, 80, 60)], 'b': [rect(0, 20, 50, 60)]}
    predictor = lambda roi: [local(roi, (20, 20, 115, 60))]
    out, diagnostic = recover(predictor, results, tiles)
    assert recover(predictor, dict(reversed(list(results.items()))), tiles) == (out, diagnostic)
    assert [p['original_polygon_ids'] for p in out] == [['a/p', 'b/p']]
    assert Polygon(out[0]['points']).equals(Polygon(rect(20, 20, 115, 60).points))
    assert diagnostic[0]['replaced_sources'] == ['a/p', 'b/p']


def test_recovery_expands_crop_and_accepts_complete_roof_with_low_iou():
    calls = []

    def predictor(roi):
        calls.append(roi)
        return [local(roi, (60, 20, roi[2] if len(calls) == 1 else 168, 50))]

    out, diagnostic = recover(predictor)
    assert calls[0][2] < calls[1][2]
    assert diagnostic[0]['attempts'][0]['candidates'][0]['reason'] == 'roi_boundary_truncation'
    assert out[0]['fusion_method'] == 'original_roi_reinference'
    assert Polygon(out[0]['points']).bounds == (60, 20, 168, 50)


def test_subpixel_inset_cut_still_enters_recovery():
    out, diagnostic = recover(lambda roi: [local(roi, (60, 20, 100, 50))],
                              {'a': [rect(60, 20, 79.25, 50)]})
    assert Polygon(out[0]['points']).bounds == (60, 20, 100, 50)
    assert diagnostic[0]['cuts'][0]['coordinate'] == 80


@pytest.mark.parametrize('scenario,reason', [
    ('unrelated', 'validation_rejected'), ('ambiguous', 'multiple_valid_candidates'),
    ('error', 'reinference_exception'),
])
def test_recovery_rejections_keep_exact_original_geometry(scenario, reason):
    def predictor(roi):
        if scenario == 'error':
            raise RuntimeError('internal message')
        if scenario == 'unrelated':
            return [local(roi, (82, 20, 95, 50))]
        return [local(roi, (60, 20, 95, 50)), local(roi, (59, 20, 96, 50), 'other')]

    out, diagnostic = recover(predictor)
    assert out[0]['review_status'] == 'pending_review'
    assert Polygon(out[0]['points']).bounds == (60, 20, 80, 50)
    assert diagnostic[0]['reason'] == reason


def test_outer_boundary_does_not_trigger_recovery():
    out, diagnostic = run({'a': [rect(0, 20, 30, 50)]})
    assert out[0]['review_status'] == 'pending_review'
    assert diagnostic[0]['reason'] == 'original_image_boundary'


@pytest.mark.parametrize('neighbor_is_fragment', [True, False])
def test_replacement_requires_cut_evidence_for_overlapping_other_component(neighbor_is_fragment):
    tile_x = 100 if neighbor_is_fragment else 85
    tiles = {'a': NS(x=0, y=0, width=80, height=100),
             'b': NS(x=tile_x, y=0, width=200-tile_x, height=100)}
    results = {'a': [rect(60, 20, 80, 50)], 'b': [rect(100-tile_x, 20, 120-tile_x, 50)]}

    def predictor(roi):
        return [local(roi, (60, 20, 121, 50))] if roi[0] == 30 else []

    out, diagnostic = recover(predictor, results, tiles)
    if neighbor_is_fragment:
        assert [p['original_polygon_ids'] for p in out] == [['a/p', 'b/p']]
        assert Polygon(out[0]['points']).bounds == (60, 20, 121, 50)
        assert diagnostic[0]['absorbed_sources'] == ['b/p']
    else:
        assert {Polygon(p['points']).bounds for p in out} == {(60, 20, 80, 50), (100, 20, 120, 50)}
        assert diagnostic[0]['reason'] == 'roi_overlaps_competing_component'
        assert diagnostic[0]['competing_sources'] == ['b/p']

from types import SimpleNamespace as NS
import pytest
from service.fusion import reconcile_evidence as reconcile


def rect(x0,y0,x1,y1, ident='p', score=.9):
    return NS(points=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]], id=ident, score=score, score_cls=score)


def tile(x=0, w=80):
    return NS(x=x,y=0,width=w,height=100)


def fuse(results, tiles=None, re=None):
    return reconcile('s',120,100,tiles or {'a':tile(),'b':tile(40)},results,re or (lambda roi: []))


def test_complete_duplicate_quality_order_and_stable_ids():
    a,b=rect(50,20,70,50,score=.8),rect(10,20,30,50)
    first,diag=fuse({'a':[a],'b':[b]})
    second,_=fuse({'b':[b],'a':[a]})
    assert first==second and diag[0]['reason']=='duplicate_selection' and len(first)==1
    assert first[0]['score']==.9
    assert first[0]['tile_ids']==['a','b']
    assert first[0]['points'][0]==[50,20]


def test_complete_replaces_truncated():
    out,d=fuse({'a':[rect(50,20,80,50)],'b':[rect(10,20,50,50)]})
    assert len(out)==1 and d[0]['reason']=='complete_fragment_selection'
    assert out[0]['fusion_method']=='complete_fragment_selection'


def test_overlap_continuation_replaces_all_without_reinference():
    tiles={'a':tile(0,70),'b':tile(50,70)}
    def re(roi):
        pytest.fail('Verified overlap should use geometric stitching')
    out,d=fuse({'a':[rect(40,20,70,50)],'b':[rect(0,20,40,50)]},tiles,re)
    assert len(out)==1 and d[0]['reason']=='polygon_union'
    assert out[0]['fusion_method']=='polygon_union'
    assert out[0]['original_polygon_ids']==['a/p','b/p']


def test_zero_reinference_preserves_pending():
    out,d=fuse({'a':[rect(40,20,80,50)],'b':[rect(0,20,50,50)]})
    assert len(out)==2 and d
    assert all(p['review_status']=='pending_review' for p in out)


def test_neighbors_stay_separate():
    out,d=fuse({'a':[rect(45,20,55,40)],'b':[rect(20,20,30,40)]})
    assert len(out)==2 and not d


def test_three_tiles_transitive_and_order():
    tiles={t:tile(0,120) for t in ['a','b','c']}
    results={t:[rect(20,20,50,50)] for t in ['c','a','b']}
    out,d=fuse(results,tiles)
    assert len(out)==1 and out[0]['tile_ids']==['a','b','c'] and d[0]['reason']=='duplicate_selection'

def test_reinference_exception_keeps_originals():
    def fail(roi):
        raise RuntimeError('GPU failure')
    out,d=fuse({'a':[rect(40,20,80,50)],'b':[rect(0,20,50,50)]},re=fail)
    assert len(out)==2 and d
    assert all(p['fusion_method']=='unresolved' for p in out)


def test_bbox_overlap_without_polygon_overlap_is_not_duplicate():
    a=NS(points=[[45,20],[55,20],[45,30]],id='p',score=.9,score_cls=.9)
    b=NS(points=[[15,30],[15,22],[7,30]],id='p',score=.9,score_cls=.9)
    out,d=fuse({'a':[a],'b':[b]})
    assert len(out)==2 and not d

def test_near_seam_inset_fragment_is_reinferred():
    # Model stops 1.5px short of the seam, rather than exactly at x=80.
    def re(roi):
        return [rect(50-roi[0],20-roi[1],100-roi[0],50-roi[1])]
    out,d=fuse({'a':[rect(50,20,78.5,50)]},re=re)
    assert len(out)==1 and not d
    assert out[0]['points'][1][0]==100
    assert out[0]['fusion_method']=='original_roi_reinference'


def test_fragment_can_recover_more_than_twice_its_area():
    def re(roi):
        # Bounds are inside the expanded ROI and source is fully covered.
        return [rect(45-roi[0],15-roi[1],95-roi[0],60-roi[1])]
    out,d=fuse({'a':[rect(65,20,80,50)]},re=re)
    assert len(out)==1 and not d
    assert out[0]['points'][0]==[45,15]


def test_zero_first_crop_retries_with_more_context():
    calls=[]
    def re(roi):
        calls.append(roi)
        if len(calls)==1:
            return []
        return [rect(45-roi[0],20-roi[1],100-roi[0],50-roi[1])]
    out,d=fuse({'a':[rect(50,20,80,50)]},re=re)
    assert len(calls)==2 and calls[1][2]>calls[0][2]
    assert len(out)==1 and not d


def test_contained_fragment_without_edge_flag_requires_roi_validation():
    # Neither detection is near a tile edge; score alone must not select the fragment.
    tiles={'a':tile(0,120),'b':tile(0,120)}
    def re(roi):
        return [rect(30-roi[0],20-roi[1],70-roi[0],60-roi[1])]
    out,d=fuse({'a':[rect(30,20,70,60,score=.8)],
                'b':[rect(40,30,60,50,score=.99)]},tiles,re)
    assert len(out)==1 and not d
    assert out[0]['original_polygon_ids']==['a/p','b/p']
    assert out[0]['fusion_method']=='original_roi_reinference'


def test_failed_retries_include_traceable_reasons():
    out,d=fuse({'a':[rect(50,20,80,50)]})
    assert out[0]['review_status']=='pending_review'
    assert d[0]['attempts']
    assert all(a['reason']=='zero_predictions' for a in d[0]['attempts'])


def test_adjacent_tile_fragments_match_along_shared_seam():
    tiles = {'a': tile(0, 60), 'b': tile(60, 60)}

    def re(roi):
        return [rect(45-roi[0], 20-roi[1], 75-roi[0], 40-roi[1])]

    output, diagnostics = fuse(
        {'a': [rect(45, 20, 60, 40)], 'b': [rect(0, 20, 15, 40)]}, tiles, re)
    assert diagnostics[0]['evidence']['matches'][0]['kind'] == 'shared_seam'
    assert len(output) == 1
    assert output[0]['original_polygon_ids'] == ['a/p', 'b/p']
    assert output[0]['bbox_xywh'] == [45, 20, 30, 20]


def test_cross_tile_bridge_does_not_collapse_two_detections_from_same_tile():
    results = {'a': [rect(40, 20, 50, 40, 'left'), rect(50, 20, 60, 40, 'right')],
               'b': [rect(0, 20, 20, 40, 'bridge')]}
    output, diagnostics = fuse(results)
    assert len(output) == 3
    assert all(p['review_status'] == 'pending_review' for p in output)
    assert diagnostics[0]['reason'] == 'multiple_detections_in_tile'


def test_independent_reinferences_cannot_publish_conflicting_replacements():
    def re(roi):
        top, bottom = (15, 39) if roi[1] < 10 else (32, 60)
        return [rect(64-roi[0], top-roi[1], 76-roi[0], bottom-roi[1])]

    tiles = {'a': tile(0, 70), 'b': tile(0, 70)}
    results = {'a': [rect(65, 20, 70, 30)], 'b': [rect(65, 45, 70, 55)]}
    output, diagnostics = fuse(results, tiles, re)
    assert len(output) == 2
    assert all(p['review_status'] == 'pending_review' for p in output)
    assert diagnostics == [{'reason': 'conflicting_reinference', 'sources': ['a/p', 'b/p']}]

def test_same_tile_complete_and_fragment_replaced_together():
    tiles = {'a': tile(0, 120)}
    calls = []

    def re(roi):
        calls.append(roi)
        return [rect(30-roi[0], 20-roi[1], 70-roi[0], 60-roi[1])]

    results = {'a': [rect(30, 20, 70, 60, 'full', .8),
                     rect(30, 20, 70, 40, 'fragment', .99)]}
    output, diagnostics = fuse(results, tiles, re)
    assert calls and not diagnostics and len(output) == 1
    assert output[0]['original_polygon_ids'] == ['a/fragment', 'a/full']
    assert output[0]['fusion_method'] == 'original_roi_reinference'
    assert output[0]['points'] == [[30,20],[70,20],[70,60],[30,60]]
    reversed_output, _ = fuse({'a': list(reversed(results['a']))}, tiles, re)
    assert reversed_output == output


def test_same_tile_nested_failure_keeps_traceable_pending_candidates():
    results = {'a': [rect(30,20,70,60,'full'), rect(30,20,70,40,'fragment')]}
    output, diagnostics = fuse(results, {'a': tile(0,120)})
    assert len(output) == 2 and diagnostics
    assert all(p['review_status'] == 'pending_review' for p in output)


def test_same_tile_neighbors_do_not_trigger_reinference():
    def re(roi):
        pytest.fail('Separate buildings must stay separate')
    output, diagnostics = fuse(
        {'a': [rect(20,20,40,40,'left'),rect(45,20,65,40,'right')]},
        {'a': tile(0,120)}, re)
    assert len(output) == 2 and not diagnostics
    assert all(p['review_status'] == 'confirmed' for p in output)

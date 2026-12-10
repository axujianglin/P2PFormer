"""Tests for the explicitly requested positive-area overlap policy."""
from types import SimpleNamespace as NS
from service.fusion import reconcile
from service.config import ServiceSettings
from shapely.geometry import Polygon


def rect(x0,y0,x1,y1,name='p',score=.9):
    return NS(id=name,points=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],score=score,score_cls=score)


def run(results,tiles=None):
    def no_roi(*args):
        raise AssertionError('Overlap policy must not be blocked by ROI verification')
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
    out,_=run({'a':[rect(20,20,80,60)]},{'a':NS(x=0,y=0,width=80,height=100)})
    assert len(out)==1 and out[0]['review_status']=='pending_review'


def test_order_and_duplicate_result_idempotency():
    p,q=rect(20,20,80,60,'full'),rect(20,20,30,60,'part')
    a,_=run({'a':[p,q,p]}); b,_=run({'a':[q,p]})
    assert a==b

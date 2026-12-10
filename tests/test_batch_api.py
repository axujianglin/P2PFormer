import time
from dataclasses import replace
from io import BytesIO
from threading import Event
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from test_service_api import settings, MockPredictor, image_bytes
from service.app import create_app
import json


def wait_result(client, sid):
    for _ in range(300):
        response=client.get('/v1/auto/batches/'+sid+'/result',headers={'X-API-Key':'test-secret'})
        if response.status_code==200:
            return response.json()
        time.sleep(.01)
    raise AssertionError('no terminal snapshot')


def create(client, sid='s', timeout=5, tiles=None):
    manifest=dict(session_id=sid,width=32,height=20,tile_count=len(tiles or [1]),
                  tiles=tiles or [dict(tile_id='a',x=0,y=0,width=32,height=20)],timeout_seconds=timeout)
    return client.post('/v1/auto/batches',headers={'X-API-Key':'test-secret'},
                       data={'manifest':json.dumps(manifest)},files={'original':('original.png',image_bytes('PNG'))})


def test_batch_idempotent_upload_and_frozen_snapshot(settings):
    with TestClient(create_app(settings,MockPredictor())) as c:
        assert create(c).status_code==200
        assert create(c).status_code==200
        for _ in range(2):
            r=c.put('/v1/auto/batches/s/tiles/a',headers={'X-API-Key':'test-secret'},
                    files={'image':('a.png',image_bytes('PNG'))})
            assert r.status_code==200
        result=wait_result(c,'s')
        assert result['status']=='succeeded' and result['polygons']==[]
        assert result==wait_result(c,'s') and result['received']==1


def test_batch_final_replaces_low_iou_fragment(settings):
    from service.predictor import PredictedPolygon

    class Predictor:
        def infer(self, image, threshold):
            points = ([[8, 4], [24, 4], [24, 16], [8, 16]] if image.shape[1] == 30
                      else [[0, 4], [4, 4], [4, 16], [0, 16]])
            assert image.shape[1] in {30, 12}
            return [PredictedPolygon(points, .9, .9)]

    tiles = [dict(tile_id='full', x=0, y=0, width=30, height=20),
             dict(tile_id='part', x=20, y=0, width=12, height=20)]
    headers = {'X-API-Key': 'test-secret'}
    with TestClient(create_app(settings, Predictor())) as c:
        assert create(c, tiles=tiles).is_success
        for tile in reversed(tiles):
            response = c.put('/v1/auto/batches/s/tiles/' + tile['tile_id'], headers=headers,
                             files={'image': ('tile.png', image_bytes('PNG', (tile['width'], 20)))})
            assert response.is_success
        result = wait_result(c, 's')
        assert wait_result(c, 's') == result
    polygon, = result['polygons']
    assert result['status'] == 'succeeded' and result['collection_mode'] == 'replace_auto'
    assert result['fusion_build'] == 'overlap-roi-recovery-v1'
    assert result['fusion_paths']['complete_fragment']['published'] == 1
    assert polygon['points'] == [[8, 4], [24, 4], [24, 16], [8, 16]]
    assert polygon['original_polygon_ids'] == ['full/building_0001', 'part/building_0001']
    assert result['diagnostics'][0]['replaced_sources'] == ['part/building_0001']


@pytest.mark.parametrize('pixel_limit,reason', [(1, 'roi_pixel_limit'), (12000, 'roi_call_limit')])
def test_batch_evidence_stays_out_of_http_and_records_roi_limit(settings, tmp_path, pixel_limit, reason):
    from service.predictor import PredictedPolygon

    settings = replace(settings, batch_fusion_policy='overlap', batch_diagnostics_dir=tmp_path,
                       batch_roi_max_pixels=pixel_limit, batch_roi_max_calls=1)

    class Predictor:
        def infer(self, pixels, threshold):
            if pixels.shape[:2] == (100, 80):
                return [PredictedPolygon([[50, 20], [80, 20], [80, 50], [50, 50]], .9, .9)]
            return []

    predictor = Predictor()
    manifest = dict(session_id='s', width=120, height=100, tile_count=1,
                    tiles=[dict(tile_id='a', x=0, y=0, width=80, height=100)])
    with TestClient(create_app(settings, predictor)) as c:
        assert c.post('/v1/auto/batches', headers={'X-API-Key': 'test-secret'},
                      data={'manifest': json.dumps(manifest)},
                      files={'original': ('original.png', image_bytes('PNG', (120, 100)))}).is_success
        response = c.put('/v1/auto/batches/s/tiles/a', headers={'X-API-Key': 'test-secret'},
                         files={'image': ('a.png', image_bytes('PNG', (80, 100)))})
        assert response.is_success
        result = wait_result(c, 's')
    assert result["pending_review_count"] == 1
    assert result["diagnostics"][0]["attempts"][-1]["reason"] == reason
    evidence, = tmp_path.glob("s-*.jsonl")
    events = [json.loads(line) for line in evidence.read_text().splitlines()]
    assert any(e["event"] == "input_polygon" and e["tile_id"] == "a" for e in events)
    assert any(e["event"] == "roi_attempts" and e["sources"] == ["a/building_0001"] for e in events)
    assert "inference_input" not in json.dumps(result)
    assert "test-secret" not in evidence.read_text()


def test_batch_audit_file_toggle_preserves_snapshot_and_model_calls(settings, tmp_path):
    from service.predictor import PredictedPolygon

    class Predictor:
        calls = 0

        def infer(self, pixels, threshold):
            self.calls += 1
            return [
                PredictedPolygon([[6, 4], [20, 4], [20, 16], [6, 16]], .9, .9),
                PredictedPolygon([[7, 5], [19, 5], [19, 15], [7, 15]], .8, .8),
                PredictedPolygon([[23, 4], [30, 12], [23, 12], [30, 4]], .7, .7),
            ]

    auth = {'X-API-Key': 'test-secret'}
    snapshots = []
    for directory in (None, tmp_path):
        predictor = Predictor()
        config = replace(settings, batch_fusion_policy='overlap', batch_diagnostics_dir=directory)
        with TestClient(create_app(config, predictor)) as client:
            assert create(client).is_success
            assert client.put('/v1/auto/batches/s/tiles/a', headers=auth,
                              files={'image': ('tile.png', image_bytes('PNG'))}).is_success
            snapshots.append(wait_result(client, 's'))
        assert predictor.calls == 1
    assert snapshots[0] == snapshots[1]
    path, = tmp_path.glob('s-*.jsonl')
    events = [json.loads(line) for line in path.read_text().splitlines()]
    publication = next(e for e in events if e['event'] == 'publication')
    assert publication['replaced_sources'] == ['a/building_0002']
    summary = events[-1]['audit_summary']
    assert summary['counts']['observed_predictions'] is None
    assert summary['counts']['tile_contours'] == 3 and summary['counts']['geometry_invalid'] == 1
    assert summary['replaced_source_count'] == 1 and summary['final_contours'] == 1


def test_missing_tiles_timeout(settings):
    with TestClient(create_app(settings,MockPredictor())) as c:
        assert create(c,timeout=1).status_code==200
        result=wait_result(c,'s')
        assert result['status']=='timed_out' and 'a' in result['failures']


def test_cancel(settings):
    with TestClient(create_app(settings,MockPredictor())) as c:
        create(c)
        c.post('/v1/auto/batches/s/cancel',headers={'X-API-Key':'test-secret'})
        assert wait_result(c,'s')['status']=='cancelled'


def test_duplicate_id_and_foreign_tile(settings):
    with TestClient(create_app(settings,MockPredictor())) as c:
        t=dict(tile_id='a',x=0,y=0,width=32,height=20)
        assert create(c,tiles=[t,t]).status_code==400
        create(c)
        assert c.put('/v1/auto/batches/s/tiles/foreign',headers={'X-API-Key':'test-secret'},
                     files={'image':('a.png',image_bytes('PNG'))}).status_code==400

def test_dimension_and_session_conflicts(settings):
    with TestClient(create_app(settings,MockPredictor())) as c:
        assert create(c).status_code==200
        assert create(c,timeout=6).status_code==409
        r=c.put('/v1/auto/batches/s/tiles/a',headers={'X-API-Key':'test-secret'},
                files={'image':('bad.png',image_bytes('PNG',(16,20)))})
        assert r.status_code==400
        c.post('/v1/auto/batches/s/cancel',headers={'X-API-Key':'test-secret'})
        wait_result(c,'s')


def test_model_failure_produces_partial_snapshot(settings):
    with TestClient(create_app(settings,MockPredictor(error=RuntimeError('failure')))) as c:
        create(c)
        c.put('/v1/auto/batches/s/tiles/a',headers={'X-API-Key':'test-secret'},
              files={'image':('a.png',image_bytes('PNG'))})
        result=wait_result(c,'s')
        assert result['status']=='partial_failed' and 'a' in result['failures']


def test_reversed_tile_delivery_and_reordered_manifest_are_deterministic(settings):
    from service.predictor import PredictedPolygon

    auth = {'X-API-Key': 'test-secret'}
    tiles = [dict(tile_id=tid, x=0, y=0, width=32, height=20)
             for tid in ('a', 'b', 'c')]
    predictor = MockPredictor([PredictedPolygon([[6, 5], [15, 5], [15, 12]], .9, .9)])
    snapshots = []
    for order in ('abc', 'cba'):
        with TestClient(create_app(settings, predictor)) as c:
            assert create(c, tiles=tiles).is_success
            assert create(c, tiles=list(reversed(tiles))).is_success
            for tid in order + order[-1]:
                assert c.put('/v1/auto/batches/s/tiles/' + tid, headers=auth,
                             files={'image': ('tile.png', image_bytes('PNG'))}).is_success
            snapshots.append(wait_result(c, 's'))
    assert snapshots[0] == snapshots[1]
    final = snapshots[0]
    assert final['image'] == {'width': 32, 'height': 20}
    assert final['summary']['polygon_count'] == 1
    assert final['polygons'][0]['tile_ids'] == ['a', 'b', 'c']

def test_batch_roi_replaces_fragment_in_final_response(settings):
    from service.predictor import PredictedPolygon

    class Predictor:
        calls = 0

        def infer(self, pixels, threshold):
            self.calls += 1
            if pixels.shape[:2] == (100, 80):
                points = [[50,20],[80,20],[80,50],[50,50]]
            elif pixels.shape[:2] == (100, 90):
                return []
            else:
                # First ROI is (34,4,112,66); recovered roof is (45,20)-(90,50).
                assert pixels.shape[:2] == (62,78)
                assert pixels[16, 41].tolist() == [3, 7, 19]  # Original RGB pixel (75, 20), decoded BGR.
                points = [[11,16],[56,16],[56,46],[11,46]]
            return [PredictedPolygon(points=points,score=.9,score_cls=.9)]

    predictor=Predictor()
    original = Image.new('RGB', (120, 100))
    original.putpixel((75, 20), (19, 7, 3))
    def encode(image):
        encoded = BytesIO()
        image.save(encoded, format='PNG')
        return encoded.getvalue()
    with TestClient(create_app(replace(settings, batch_fusion_policy='overlap'), predictor)) as c:
        manifest=dict(session_id='roi',width=120,height=100,tile_count=2,
                      tiles=[dict(tile_id='a',x=0,y=0,width=80,height=100),
                             dict(tile_id='b',x=30,y=0,width=90,height=100)])
        r=c.post('/v1/auto/batches',headers={'X-API-Key':'test-secret'},
                 data={'manifest':json.dumps(manifest)},
                 files={'original':('original.png',encode(original))})
        assert r.status_code==200
        assert c.put('/v1/auto/batches/roi/tiles/a',headers={'X-API-Key':'test-secret'},
                     files={'image':('a.png',encode(original.crop((0, 0, 80, 100))))}).is_success
        assert c.put('/v1/auto/batches/roi/tiles/b',headers={'X-API-Key':'test-secret'},
                     files={'image':('b.png',encode(original.crop((30, 0, 120, 100))))}).is_success
        result=wait_result(c,'roi')
        assert result['status']=='succeeded'
        assert result['collection_mode']=='replace_auto' and result['fusion_version']=='2'
        assert result['pending_review_count']==0 and len(result['polygons'])==1
        p=result['polygons'][0]
        assert p['fusion_method']=='original_roi_reinference'
        assert p['points']==[[45,20],[90,20],[90,50],[45,50]]
        assert p['original_polygon_ids']==['a/building_0001']
        assert predictor.calls==3


@pytest.mark.parametrize('stop', ['cancelled', 'timed_out'])
def test_interruption_during_roi_freezes_pending_result_and_keeps_gpu_gate(settings, stop):
    from service.predictor import PredictedPolygon

    started, release = Event(), Event()

    class Predictor:
        def infer(self, pixels, threshold):
            if pixels.shape[:2] == (100, 80):
                return [PredictedPolygon([[50, 20], [80, 20], [80, 50], [50, 50]], .9, .9)]
            started.set()
            release.wait(3)
            return []

    auth = {'X-API-Key': 'test-secret'}
    base = '/v1/auto/batches'
    app = create_app(replace(settings, batch_fusion_policy='overlap'), Predictor())
    with TestClient(app) as c:
        try:
            manifest = dict(session_id='cancel-roi', width=120, height=100, tile_count=1,
                            timeout_seconds=1 if stop == 'timed_out' else 5,
                            tiles=[dict(tile_id='a', x=0, y=0, width=80, height=100)])
            assert c.post(base, headers=auth, data={'manifest': json.dumps(manifest)},
                          files={'original': ('original.png', image_bytes('PNG', (120, 100)))}).is_success
            assert c.put(base + '/cancel-roi/tiles/a', headers=auth,
                         files={'image': ('a.png', image_bytes('PNG', (80, 100)))}).is_success
            assert started.wait(2)
            if stop == 'cancelled':
                assert c.post(base + '/cancel-roi/cancel', headers=auth).is_success
            result = wait_result(c, 'cancel-roi')
            assert result['status'] == stop
            assert result['pending_review_count'] == 1
            assert result['diagnostics'][0]['attempts'][0]['reason'] == stop
            assert app.state.runtime.current_jobs == 1
        finally:
            release.set()
        assert wait_result(c, 'cancel-roi') == result


def test_overlap_policy_is_used_by_batch_http(settings):
    from service.predictor import PredictedPolygon
    settings = replace(settings, batch_fusion_policy='overlap')
    predictions=[PredictedPolygon([[4,4],[24,4],[24,16],[4,16]],.8,.8),
                 PredictedPolygon([[4,4],[10,4],[10,16],[4,16]],.99,.99)]
    with TestClient(create_app(settings,MockPredictor(predictions))) as c:
        assert create(c).is_success
        assert c.put('/v1/auto/batches/s/tiles/a',headers={'X-API-Key':'test-secret'},
                     files={'image':('a.png',image_bytes('PNG'))}).is_success
        result=wait_result(c,'s')
        assert result['fusion_policy']=='overlap'
        assert len(result['polygons'])==1
        assert len(result['polygons'][0]['original_polygon_ids'])==2
        assert result['polygons'][0]['score']==.8

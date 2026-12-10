"""In-process batch coordinator; model calls share the legacy GPU gate."""
import asyncio
import hashlib
import json
import logging
import time
from typing import List

import numpy as np
from fastapi import Depends, File, Form, UploadFile
from pydantic import BaseModel, StrictInt, constr
from starlette.concurrency import run_in_threadpool

from .batch_diagnostics import BatchDiagnostics
from .fusion import FUSION_BUILD, ReinferenceUnavailable, pending_snapshot, reconcile
from .predictor import P2PFormerPredictor

LOGGER = logging.getLogger("p2pformer.service.batches")
PathId = constr(strict=True, min_length=1, max_length=128,
                pattern=r"^[A-Za-z0-9_-]+$") if hasattr(BaseModel, "model_validate") else constr(
                    strict=True, min_length=1, max_length=128, regex=r"^[A-Za-z0-9_-]+$")


class Tile(BaseModel):
    tile_id: PathId
    x: StrictInt
    y: StrictInt
    width: StrictInt
    height: StrictInt


class Manifest(BaseModel):
    session_id: PathId
    width: StrictInt
    height: StrictInt
    tile_count: StrictInt
    tiles: List[Tile]
    score_threshold: float = .5
    timeout_seconds: StrictInt = 300


def install_batches(app, state, settings, authorize, decode, build, Error):
    sessions = {}
    tasks = set()
    app.state.batch_sessions = sessions

    def interrupted(s):
        return s['stop'] or ('timed_out' if time.monotonic() >= s['deadline'] else None)

    def background(coro):
        task = asyncio.create_task(coro)
        tasks.add(task)

        def done(finished):
            tasks.discard(finished)
            if not finished.cancelled():
                finished.exception()

        task.add_done_callback(done)
        return task

    def get(sid):
        if sid not in sessions:
            raise Error(404, 'not_found', 'Unknown batch session')
        return sessions[sid]

    def view(s):
        return dict(session_id=s['m'].session_id, status=s['status'],
                    received=len(s['hashes']), completed=len(s['results']),
                    tile_count=s['m'].tile_count, failures=s['failures'],
                    final=s['snapshot'] is not None)

    async def predict(s, image, start_deadline, context):
        while (not interrupted(s) and s['snapshot'] is None
               and time.monotonic() < start_deadline):
            if state.try_start_job():
                break
            await asyncio.sleep(.02)
        else:
            raise RuntimeError('batch_closed')
        try:
            if not state.model_ready:
                raise RuntimeError('model_unavailable')
            def infer():
                audit = s['audit']
                kwargs = {}
                if audit:
                    audit("inference_input", **context, input_size=[image.shape[1], image.shape[0]],
                          score_threshold=s['m'].score_threshold)
                if audit and isinstance(state.predictor, P2PFormerPredictor):
                    kwargs['audit'] = lambda event, **fields: audit(event, **context, **fields)
                raw = state.predictor.infer(
                    np.ascontiguousarray(image), s['m'].score_threshold, **kwargs)
                polygons = build(raw, image.shape[1], image.shape[0], settings.model_name)
                if audit:
                    audit("inference_output", **context, polygon_count=len(polygons))
                    for p in polygons:
                        audit("input_polygon", **context, polygon_id=p.id, points=p.points,
                              score=p.score, score_cls=p.score_cls, coordinate_space="input_image_pixel")
                return polygons
            return await run_in_threadpool(infer)
        finally:
            state.finish_job()

    async def wait_prediction(s, job, max_seconds):
        end = time.monotonic() + max_seconds
        # A native model call owns the gate until it actually returns.
        while not interrupted(s):
            if job.done():
                return job.result()
            if time.monotonic() >= end:
                break
            await asyncio.sleep(.02)
        raise TimeoutError()

    async def finish(s, status):
        if s['snapshot'] is not None or s['finishing']:
            return
        s['finishing'] = True
        s['status'] = 'finalizing'
        m = s['m']
        # Reconciliation runs in a worker; route all reinference through the same GPU gate.
        loop = asyncio.get_running_loop()
        async def crop(roi, sources):
            reason = interrupted(s)
            if reason:
                return [], reason
            x0,y0,x1,y1 = roi
            if (x1-x0)*(y1-y0) > settings.batch_roi_max_pixels:
                return [], 'roi_pixel_limit'
            if s['roi_calls'] >= settings.batch_roi_max_calls:
                return [], 'roi_call_limit'
            s['roi_calls'] += 1
            job = background(predict(s, s['original'][y0:y1, x0:x1].copy(),
                                     time.monotonic() + 60, dict(roi=list(roi), sources=sources)))
            try:
                return await wait_prediction(s, job, 60), None
            except TimeoutError:
                return [], interrupted(s) or 'roi_timeout'
            except Exception:
                LOGGER.exception("Batch ROI inference failed for session %r at %r", m.session_id, roi)
                raise

        def reinfer(roi, sources=None):
            predictions, reason = asyncio.run_coroutine_threadsafe(crop(roi, sources), loop).result()
            if reason:
                raise ReinferenceUnavailable(reason)
            return predictions
        fusion_paths = {}
        try:
            polygons, diagnostics = await run_in_threadpool(
                reconcile, m.session_id, m.width, m.height,
                {t.tile_id:t for t in m.tiles}, dict(s['results']), reinfer, s['audit'],
                settings.batch_boundary_tolerance_px, fusion_paths, settings.batch_smaller_coverage,
                settings.batch_fusion_policy)
        except Exception:
            LOGGER.exception("Batch reconciliation failed for session %r", m.session_id)
            polygons, diagnostics = pending_snapshot(
                m.session_id, m.width, m.height, {t.tile_id: t for t in m.tiles},
                s['results'], s['audit'])
            diagnostics.append({'reason': 'finalization_failed'})
        status = interrupted(s) or status
        s['status'] = status if status != 'succeeded' else (
            'partial_failed' if s['failures'] or any(
                d['reason'] not in {'cut_edge_quality_selection', 'polygon_union',
                                    'complete_fragment_selection', 'duplicate_selection', 'direct_selection_rejected',
                                    'polygon_union_rejected', 'original_roi_reinference'} for d in diagnostics
            ) or any(p['review_status'] == 'pending_review' for p in polygons) else 'succeeded')
        s['snapshot'] = dict(**view(s), coordinate_space='original_image_pixel',
                             polygons=polygons, diagnostics=diagnostics,
                             protocol_version=settings.protocol_version,
                             image=dict(width=m.width, height=m.height),
                             summary=dict(polygon_count=len(polygons), score_threshold=m.score_threshold),
                             collection_mode='replace_auto', fusion_version='2',
                             fusion_policy=settings.batch_fusion_policy,
                             fusion_build=FUSION_BUILD, fusion_paths=fusion_paths,
                             pending_review_count=sum(p['review_status'] == 'pending_review' for p in polygons))
        s['snapshot']['final'] = True
        if s['audit']:
            for polygon in polygons:
                s['audit']("publication", polygon_id=polygon['id'],
                           sources=polygon['original_polygon_ids'],
                           fusion_method=polygon['fusion_method'],
                           review_status=polygon['review_status'])
            s['audit']("batch_final", status=s['status'], polygon_count=len(polygons),
                       fusion_build=FUSION_BUILD, fusion_paths=fusion_paths)
            s['audit'].finish()
        LOGGER.info(
            'Batch finalized session=%r fusion_version=2 status=%s tiles=%d/%d '
            'final_polygons=%d pending_review=%d diagnostics=%d collection_mode=replace_auto',
            m.session_id, s['status'], len(s['results']), m.tile_count, len(polygons),
            s['snapshot']['pending_review_count'], len(diagnostics))
        s['images'].clear()
        s['original'] = None

    async def worker(s):
        while s['snapshot'] is None and not s['finishing']:
            if s['stop'] or time.monotonic() >= s['deadline']:
                status = s['stop'] or 'timed_out'
                for t in s['m'].tiles:
                    if t.tile_id not in s['results'] and t.tile_id not in s['failures']:
                        s['failures'][t.tile_id] = 'cancelled' if status == 'cancelled' else 'missing_or_unfinished_tile'
                await finish(s, status)
                return
            pending = sorted(set(s['images']) - set(s['results']) - set(s['failures']))
            if pending:
                tid = pending[0]
                try:
                    job = background(predict(s, s['images'].pop(tid), s['deadline'], dict(tile_id=tid)))
                    s['results'][tid] = await wait_prediction(s, job, s['m'].timeout_seconds)
                except TimeoutError:
                    s['failures'][tid] = interrupted(s) or 'inference_timeout'
                except Exception:
                    LOGGER.exception("Batch tile inference failed for session %r tile %r",
                                     s['m'].session_id, tid)
                    s['failures'][tid] = 'inference_failed'
            elif len(s['results']) + len(s['failures']) == s['m'].tile_count:
                await finish(s, 'succeeded')
                return
            else:
                await asyncio.sleep(.05)

    async def read(upload):
        data = await upload.read(settings.max_upload_bytes + 1)
        if not data or len(data) > settings.max_upload_bytes:
            raise Error(413, 'image_size', 'Empty or oversized upload')
        return data, decode(data, upload.filename)

    @app.post('/v1/auto/batches', dependencies=[Depends(authorize)])
    async def create(manifest: str = Form(...), original: UploadFile = File(...)):
        try:
            m = (Manifest.model_validate_json(manifest) if hasattr(Manifest, 'model_validate_json')
                 else Manifest.parse_raw(manifest))
            ids = [t.tile_id for t in m.tiles]
            if not (0 < m.width * m.height <= 64000000 and m.width > 0 and m.height > 0):
                raise ValueError('dimensions')
            if not (0 < m.tile_count == len(ids) <= 4096 and len(set(ids)) == len(ids)):
                raise ValueError('tile IDs')
            if not (0 <= m.score_threshold <= 1 and 1 <= m.timeout_seconds <= 3600):
                raise ValueError('threshold or timeout')
            if not (all(t.x >= 0 and t.y >= 0 and t.width > 0 and t.height > 0 and
                       t.x+t.width <= m.width and t.y+t.height <= m.height for t in m.tiles)):
                raise ValueError('tile ranges')
        except Exception:
            raise Error(400, 'invalid_manifest', 'Invalid dimensions, IDs, threshold or tile ranges')
        data, pixels = await read(original)
        if pixels.shape[:2] != (m.height, m.width):
            raise Error(400, 'dimension_mismatch', 'Original dimensions differ from manifest')
        payload = m.model_dump() if hasattr(m, 'model_dump') else m.dict()
        payload['tiles'].sort(key=lambda tile: tile['tile_id'])
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode() + data).hexdigest()
        if m.session_id in sessions:
            s = get(m.session_id)
            if s['fingerprint'] != fingerprint:
                raise Error(409, 'session_conflict', 'Session ID already belongs to another batch')
            return view(s)
        if len(sessions) >= 32:
            raise Error(503, 'session_capacity', 'Session capacity reached; restart after exporting results')
        audit = None
        if settings.batch_diagnostics_dir:
            try:
                audit = BatchDiagnostics(settings.batch_diagnostics_dir, m.session_id,
                                         settings.batch_diagnostics_bytes)
                audit("batch_manifest", manifest=payload)
            except OSError:
                LOGGER.warning("Could not initialize batch diagnostic recording")
        s = dict(m=m, fingerprint=fingerprint, original=pixels, images={}, hashes={}, results={}, failures={},
                 audit=audit, roi_calls=0,
                 status='running', snapshot=None, finishing=False, stop=None,
                 deadline=time.monotonic()+m.timeout_seconds)
        sessions[m.session_id] = s
        background(worker(s))
        return view(s)

    @app.put('/v1/auto/batches/{sid}/tiles/{tid}', dependencies=[Depends(authorize)])
    async def upload(sid: str, tid: str, image: UploadFile = File(...)):
        s = get(sid)
        t = next((t for t in s['m'].tiles if t.tile_id == tid), None)
        if t is None:
            raise Error(400, 'unknown_tile', 'Tile is not in this batch')
        data, pixels = await read(image)
        if pixels.shape[:2] != (t.height, t.width):
            raise Error(400, 'dimension_mismatch', 'Tile dimensions differ from manifest')
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        if tid in s['hashes']:
            if s['hashes'][tid] != digest:
                raise Error(409, 'tile_conflict', 'Duplicate tile has different pixels')
            return view(s)
        if s['snapshot'] is not None or s['finishing'] or interrupted(s):
            raise Error(409, 'batch_closed', 'Batch no longer accepts tiles')
        region = s['original'][t.y:t.y+t.height,t.x:t.x+t.width]
        if not np.array_equal(pixels, region):
            raise Error(400, 'tile_pixel_mismatch', 'Tile must exactly match the declared original region')
        s['images'][tid] = region
        s['hashes'][tid] = digest
        return view(s)

    @app.get('/v1/auto/batches/{sid}', dependencies=[Depends(authorize)])
    async def progress(sid: str):
        return view(get(sid))

    @app.get('/v1/auto/batches/{sid}/result', dependencies=[Depends(authorize)])
    async def result(sid: str):
        s = get(sid)
        if s['snapshot'] is None:
            raise Error(409, 'batch_not_terminal', 'Final snapshot is not ready')
        return s['snapshot']

    @app.post('/v1/auto/batches/{sid}/cancel', dependencies=[Depends(authorize)])
    async def cancel(sid: str):
        s = get(sid)
        if s['snapshot'] is None and not interrupted(s):
            s['stop'] = 'cancelled'
        return view(s)

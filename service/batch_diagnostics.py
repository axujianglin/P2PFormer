"""Bounded, opt-in JSON Lines evidence for server operators."""
import json
import logging
import math
import os
import threading
from collections import Counter
from pathlib import Path
from uuid import uuid4


LOGGER = logging.getLogger(__name__)

def point_evidence(points):
    safe = [[float(v) if math.isfinite(v) else None for v in point] for point in points]
    finite = [p for p in safe if None not in p]
    bounds = ([min(x for x, _ in finite), min(y for _, y in finite),
               max(x for x, _ in finite), max(y for _, y in finite)] if finite else None)
    return dict(points=safe, point_count=len(safe), finite=bool(safe) and len(safe) == len(finite),
                distinct_vertices=len({tuple(p) for p in finite}), bbox_xyxy=bounds)


class BatchDiagnostics:
    def __init__(self, directory, session_id, byte_limit):
        self.session_id = session_id
        self.score_threshold = None
        self.path = Path(directory) / f"{session_id}-{uuid4().hex}.jsonl" if directory else None
        self.limit = byte_limit
        self.written = 0
        self.closed = False
        self.file_stopped = False
        self.counts = Counter()
        self.filters = Counter()
        self.roi_outcomes = Counter()
        self.replaced_sources = set()
        self.replacements = {}
        self.lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            LOGGER.info("Batch evidence session=%s path=%s max_bytes=%d", session_id, self.path, byte_limit)

    def __call__(self, event, **fields):
        with self.lock:
            if self.closed:
                return
            if event == "batch_manifest":
                self.score_threshold = fields["manifest"].get("score_threshold")
            if self.score_threshold is not None:
                fields.setdefault("score_threshold", self.score_threshold)
            self._observe(event, fields)
            if not self.path or self.file_stopped:
                return
            try:
                line = (json.dumps(dict(event=event, session_id=self.session_id, **fields), allow_nan=False,
                                   separators=(",", ":")) + "\n").encode()
            except (TypeError, ValueError):
                line = b'{"event":"unserializable_evidence"}\n'
            if self.written + len(line) > self.limit - 64:
                line = (json.dumps(dict(event="capacity_reached", session_id=self.session_id,
                                        omitted_events=True)) + "\n").encode()
                if len(line) > 64:
                    line = b'{"event":"capacity_reached","omitted_events":true}\n'
                self.file_stopped = True
                LOGGER.warning("Batch evidence truncated session=%s path=%s max_bytes=%d",
                               self.session_id, self.path, self.limit)
                if self.written + len(line) > self.limit:
                    return
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "ab") as stream:
                    stream.write(line)
                self.written += len(line)
            except OSError:
                self.file_stopped = True
                LOGGER.warning("Batch evidence write failed session=%s path=%s", self.session_id, self.path)

    def _observe(self, event, fields):
        stage = fields.get("stage", event)
        action = fields.get("action")
        reason = fields.get("reason")
        if event == "detector_observation":
            self.counts["observed_predictions"] += fields["count"]
            kind = "roi" if fields.get("roi") else "tile"
            self.counts[f"{kind}_observed_predictions"] += fields["count"]
            self.counts[f"{kind}_post_nms_observations"] += 1
            self.counts["post_nms_observations"] += 1
            if fields["count"] == 0:
                self.counts["zero_post_nms_inferences"] += 1
                LOGGER.info("Contour session=%s stage=post_nms tile=%s roi=%s count=0 "
                            "reason=zero_post_nms_detections earlier_filter=unobserved",
                            self.session_id, fields.get("tile_id"), fields.get("roi"))
        if event == "inference_output":
            kind = "roi" if fields.get("roi") else "tile"
            self.counts[f"{kind}_contours"] += fields["polygon_count"]
        if event == "tile_geometry":
            self.counts["geometry_valid" if fields.get("geometry_valid") else "geometry_invalid"] += 1
        if event == "roi_attempts":
            self.roi_outcomes.update(a["reason"] for a in fields["attempts"])
            for i, attempt in enumerate(fields["attempts"], 1):
                if attempt["reason"] not in {"validated_geometry", "validated_roi"}:
                    LOGGER.info("Contour session=%s stage=roi_attempt roi=%s round=%d sources=%s reason=%s",
                                self.session_id, attempt["roi"], i, fields["sources"], attempt["reason"])
        if event == "candidate_group":
            self.counts["candidate_groups"] += 1
        if event in {"selection", "overlap_component"}:
            self.replacements[fields["output_id"]] = fields["replaced_sources"]
        if event == "publication":
            self.replaced_sources.update(fields.get("replaced_sources", []))
        if reason == "duplicate_source_result":
            self.counts["duplicate_source_observations"] += 1
        elif action in {"filter", "abort"}:
            self.filters[f"{stage}/{reason}"] += 1
        if action in {"filter", "abort", "pending_review"}:
            LOGGER.info("Contour session=%s stage=%s tile=%s roi=%s source=%s model_index=%s "
                        "bbox_original_xyxy=%s action=%s reason=%s score=%s threshold=%s "
                        "points=%s distinct=%s area=%s detail=%s",
                        self.session_id, stage, fields.get("tile_id"), fields.get("roi"),
                        fields.get("source") or fields.get("sources"), fields.get("model_index"),
                        fields.get("original_bbox_xyxy"), action, reason, fields.get("score"),
                        fields.get("score_threshold"), fields.get("point_count"),
                        fields.get("distinct_vertices"), fields.get("area"),
                        fields.get("validity") or fields.get("fragment_coverage") or fields.get("tolerance_xy"))

    def summary(self):
        with self.lock:
            counts = {key: self.counts[key] for key in (
                "observed_predictions", "post_nms_observations", "zero_post_nms_inferences",
                "tile_observed_predictions", "roi_observed_predictions",
                "tile_post_nms_observations", "roi_post_nms_observations",
                "tile_contours", "roi_contours", "geometry_valid", "geometry_invalid", "candidate_groups",
                "duplicate_source_observations")}
            for prefix in ("", "tile_", "roi_"):
                if not counts[prefix + "post_nms_observations"]:
                    counts[prefix + "observed_predictions"] = None
            successful = sum(self.roi_outcomes[r] for r in ("validated_geometry", "validated_roi"))
            return dict(counts=counts, filters=dict(self.filters),
                        roi_outcomes=dict(self.roi_outcomes),
                        roi_attempts=sum(self.roi_outcomes.values()), roi_validated=successful,
                        roi_attempts_unsuccessful=sum(self.roi_outcomes.values())-successful,
                        replaced_source_count=len(self.replaced_sources))

    def finish(self):
        with self.lock:
            self.closed = True

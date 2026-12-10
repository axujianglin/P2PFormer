"""Adapter around the repository's existing single-image inference path."""

import logging
import math
from dataclasses import dataclass
from types import MethodType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ServiceSettings
from .batch_diagnostics import point_evidence

LOGGER = logging.getLogger("p2pformer.service.predictor")


@dataclass
class PredictedPolygon:
    points: List[List[float]]
    score: float
    score_cls: float
    model_index: Optional[int] = None


def _project_model_points(points, meta):
    """Project observed model points for diagnosis without clipping."""
    projected = np.asarray(points, dtype=float).reshape(-1, 2).copy()
    h, w = meta["img_shape"][:2]
    direction = meta.get("flip_direction", "horizontal") if meta.get("flip") else None
    if direction in {"horizontal", "diagonal"}:
        projected[:, 0] = w - projected[:, 0]
    if direction in {"vertical", "diagonal"}:
        projected[:, 1] = h - projected[:, 1]
    scale = np.asarray(meta["scale_factor"], dtype=float).reshape(-1)
    xy_scale = scale[:2] if scale.size >= 2 else scale
    if not len(xy_scale) or not np.isfinite(xy_scale).all() or (xy_scale <= 0).any():
        return []
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        return (projected / xy_scale).tolist()


def restore_polygon_to_original(
    points: Sequence[Sequence[float]],
    image_meta: Dict[str, Any],
    original_width: int,
    original_height: int,
    bbox_xyxy: Sequence[float] = (),
    roi_expand_scale: float = 1.0,
    reject=None,
    observe=None,
) -> List[List[float]]:
    """Undo MMDetection flip and resize for a polygon.

    P2PFormer creates line/polygon coordinates in ``img_shape`` (the resized
    image before right/bottom padding). MMDetection's ``scale_factor`` is
    ``[w_scale, h_scale, w_scale, h_scale]``. No crop is present in the
    repository test pipelines.
    """

    array = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    if not np.isfinite(array).all():
        if reject:
            reject("non_finite_points")
        return []

    image_height, image_width = image_meta["img_shape"][:2]
    if image_meta.get("flip", False):
        direction = image_meta.get("flip_direction", "horizontal")
        if direction in {"horizontal", "diagonal"}:
            array[:, 0] = image_width - array[:, 0]
        if direction in {"vertical", "diagonal"}:
            array[:, 1] = image_height - array[:, 1]
    if observe:
        observe(after_inverse_flip=point_evidence(array)["points"])

    scale_factor = np.asarray(image_meta["scale_factor"], dtype=np.float64)
    if scale_factor.size == 1:
        width_scale = height_scale = float(scale_factor[0])
    else:
        width_scale, height_scale = map(float, scale_factor[:2])
    if width_scale <= 0.0 or height_scale <= 0.0:
        if reject:
            reject("invalid_preprocessing_scale")
        raise ValueError("Invalid image scale factor produced by preprocessing")

    array[:, 0] /= width_scale
    array[:, 1] /= height_scale
    if observe:
        observe(after_inverse_resize=point_evidence(array)["points"])

    # Line points are sigmoid-bounded inside an RoI enlarged by
    # ``line_head.expand_scale`` (1.1 in the supplied configs). A detection
    # touching an image edge can therefore legitimately produce a point just
    # outside the image. Permit only that architecture-defined margin plus a
    # small resize-rounding allowance; reject larger excursions so clipping
    # cannot conceal a bad coordinate transform.
    tolerance_x = 1.0
    tolerance_y = 1.0
    if len(bbox_xyxy) >= 4:
        bbox = np.asarray(bbox_xyxy[:4], dtype=np.float64)
        if np.isfinite(bbox).all():
            expansion = max(0.0, float(roi_expand_scale) - 1.0) / 2.0
            tolerance_x += max(0.0, float(bbox[2] - bbox[0])) * expansion
            tolerance_y += max(0.0, float(bbox[3] - bbox[1])) * expansion
    if (
        (array[:, 0] < -tolerance_x).any()
        or (array[:, 0] > original_width + tolerance_x).any()
        or (array[:, 1] < -tolerance_y).any()
        or (array[:, 1] > original_height + tolerance_y).any()
    ):
        if observe:
            observe(tolerance_xy=[tolerance_x, tolerance_y])
        if reject:
            reject("outside_restore_tolerance")
        return []

    array[:, 0] = np.clip(array[:, 0], 0.0, float(original_width))
    array[:, 1] = np.clip(array[:, 1], 0.0, float(original_height))
    restored = array.tolist()
    if observe:
        observe(after_clipping=point_evidence(restored)["points"])
    if len(restored) > 1 and np.allclose(restored[0], restored[-1]):
        restored.pop()
    if len({(point[0], point[1]) for point in restored}) < 3:
        if reject:
            reject("fewer_than_three_distinct_points")
        return []
    return [[float(x), float(y)] for x, y in restored]


class P2PFormerPredictor:
    """Load P2PFormer once and expose vector polygon inference."""

    def __init__(self, settings: ServiceSettings) -> None:
        self.settings = settings
        self.model = None

    def load(self) -> None:
        """Load the existing MMDetection model and checkpoint once."""

        # Imports stay lazy so health/config tests do not require CUDA/MMCV.
        from mmdet.apis import init_detector

        self.model = init_detector(
            str(self.settings.config_path),
            str(self.settings.checkpoint_path),
            device=self.settings.device,
        )

    def infer(
        self, image_bgr: np.ndarray, score_threshold: float, *, audit=None
    ) -> List[PredictedPolygon]:
        if self.model is None:
            raise RuntimeError("The model is not loaded")

        from mmdet.apis import inference_detector

        captured: Dict[str, Any] = {}

        def capture_converter(
            model: Any,
            contours: Any,
            labels: Any,
            bboxes: Any,
            image_metas: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            captured["contours"] = [
                [np.asarray(polygon, dtype=np.float64).copy()
                 for polygon in image_polygons]
                for image_polygons in contours
            ]
            captured["bboxes"] = [
                item.detach().cpu().numpy().copy() for item in bboxes
            ]
            captured["image_metas"] = [dict(meta) for meta in image_metas]
            if audit:
                counts = [[len(items) for items in batch] for batch in (contours, bboxes, labels)]
                if counts[0] != counts[1] or counts[1] != counts[2]:
                    audit("output_index_layout", stage="model_output", reason="batch_or_label_count_mismatch",
                          contour_counts=counts[0], bbox_counts=counts[1], label_counts=counts[2])
            # P2PFormer's public inference result rasterizes these vectors to
            # full-size masks. The HTTP protocol needs the vectors, so avoid
            # that lossy and memory-heavy conversion while preserving the
            # tuple shape consumed by P2PFormerSegmentor.simple_test.
            return tuple(
                (
                    [[] for _ in range(model.bbox_head.num_classes)],
                    image_bboxes,
                    image_labels,
                )
                for image_bboxes, image_labels in zip(bboxes, labels)
            )

        self.model.convert_contour2mask = MethodType(
            capture_converter, self.model
        )
        try:
            inference_detector(self.model, image_bgr)
        finally:
            del self.model.convert_contour2mask

        if audit:
            test_cfg = getattr(self.model.bbox_head, "test_cfg", None) or {}
            audit("detector_observation", stage="post_nms_before_request_threshold",
                  count=len(captured["bboxes"][0]) if "bboxes" in captured else 0,
                  reason="post_nms_output" if "bboxes" in captured and len(captured["bboxes"][0])
                  else "zero_post_nms_detections",
                  model_test_cfg={key: test_cfg.get(key) for key in
                                  ("score_thr", "nms", "max_per_img", "nms_pre", "min_bbox_size")},
                  score_threshold=score_threshold, pre_nms_observable=False,
                  zero_output_interpretation="cannot_distinguish_nms_or_earlier_miss")
        if "contours" not in captured:
            # The model bypasses polygon construction when no boxes exist.
            LOGGER.info(
                "Inference result summary: raw=0 accepted=0 "
                "(zero post-NMS detections)"
            )
            return []

        height, width = image_bgr.shape[:2]
        polygons = captured["contours"][0]
        bboxes = captured["bboxes"][0]
        image_meta = captured["image_metas"][0]
        roi_expand_scale = float(
            getattr(self.model.line_head, "expand_scale", 1.0)
        )
        if len(polygons) != len(bboxes):
            if audit:
                audit("output_alignment", stage="model_output", action="abort",
                      reason="contour_bbox_count_mismatch", contour_count=len(polygons),
                      bbox_count=len(bboxes))
            raise RuntimeError("P2PFormer returned misaligned polygons and boxes")

        predictions = []
        invalid_score_count = 0
        below_threshold_count = 0
        invalid_polygon_count = 0
        finite_scores = []
        for index, (polygon, bbox) in enumerate(zip(polygons, bboxes)):
            if len(bbox) < 5 and audit:
                audit("output_alignment", stage="model_output", action="abort",
                      reason="invalid_bbox_row", model_index=index, bbox_column_count=len(bbox))
            score = float(bbox[4])
            metrics = {}
            def record(reason):
                if audit:
                    raw = point_evidence(polygon.reshape(-1, 2))
                    contour_bbox = raw.pop("bbox_xyxy")
                    try:
                        local = point_evidence(_project_model_points(polygon, image_meta))
                        det_bounds = point_evidence(_project_model_points(bbox[:4], image_meta))["bbox_xyxy"]
                    except (TypeError, ValueError, KeyError):
                        local = point_evidence([])
                        det_bounds = None
                    audit("model_contour", model_index=index,
                          stage=("request_threshold" if reason in {"invalid_score", "below_threshold"}
                                 else "coordinate_restore"),
                          action={"restored": "retain", "invalid_preprocessing_scale": "abort"}.get(reason, "filter"),
                          reason=reason, coordinate_space="model_resized_image_pixel",
                          **raw, model_contour_bbox_xyxy=contour_bbox,
                          bbox_xyxy=[float(v) if math.isfinite(v) else None for v in bbox[:4]],
                          input_bbox_xyxy=local["bbox_xyxy"] or det_bounds,
                          input_bbox_basis="projected_contour" if local["bbox_xyxy"] else
                          ("projected_detection_box" if det_bounds else "unavailable"),
                          input_detection_bbox_xyxy=det_bounds, input_points=local["points"],
                          score=score if math.isfinite(score) else None,
                          model_size=list(map(int, image_meta["img_shape"][:2][::-1])),
                          input_size=[width, height], **metrics,
                          roi_expand_scale=roi_expand_scale,
                          **{name: list(map(int, image_meta[name])) for name in
                             ("img_shape", "ori_shape", "pad_shape") if image_meta.get(name) is not None},
                          scale_factor=[float(v) if math.isfinite(v) else None
                                        for v in np.asarray(image_meta["scale_factor"]).reshape(-1)],
                          flip=bool(image_meta.get("flip", False)),
                          flip_direction=image_meta.get("flip_direction"))
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                invalid_score_count += 1
                record("invalid_score")
                continue
            finite_scores.append(score)
            if score < score_threshold:
                below_threshold_count += 1
                record("below_threshold")
                continue
            points = restore_polygon_to_original(
                polygon,
                image_meta,
                width,
                height,
                bbox_xyxy=bbox[:4],
                roi_expand_scale=roi_expand_scale,
                reject=record if audit else None,
                observe=metrics.update if audit and getattr(audit, "capture_stages", True) else None,
            )
            if len(points) < 3:
                invalid_polygon_count += 1
                continue
            predictions.append(
                PredictedPolygon(
                    points=points, score=score, score_cls=score, model_index=index
                )
            )
            record("restored")
        image_height, image_width = image_meta["img_shape"][:2]
        scale_factor = np.asarray(
            image_meta["scale_factor"], dtype=np.float64
        ).reshape(-1)
        width_scale = float(scale_factor[0])
        height_scale = float(
            scale_factor[0] if scale_factor.size == 1 else scale_factor[1]
        )
        score_range = (
            "none" if not finite_scores else
            f"{min(finite_scores):.6f}..{max(finite_scores):.6f}"
        )
        LOGGER.info(
            "Inference result summary: raw=%d accepted=%d "
            "below_threshold=%d invalid_score=%d invalid_polygon=%d "
            "threshold=%.6f score_range=%s original_size=%dx%d "
            "model_image_size=%dx%d scale=(%.6f,%.6f)",
            len(polygons),
            len(predictions),
            below_threshold_count,
            invalid_score_count,
            invalid_polygon_count,
            score_threshold,
            score_range,
            width,
            height,
            image_width,
            image_height,
            width_scale,
            height_scale,
        )
        if invalid_polygon_count:
            LOGGER.warning(
                "Skipped %d invalid or out-of-bounds polygon(s) out of %d",
                invalid_polygon_count,
                len(polygons),
            )
        return predictions


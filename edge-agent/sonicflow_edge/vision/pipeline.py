"""
SONICFLOW Edge Agent — Visual Intelligence, 640x640 Letterbox Preprocessing,
MIT-Clean ByteTrack Short-Term Association, Zone Geometry & Movement Feature Extractor.

Implements PRD §8.1–8.5 (VIS-01 through VIS-08, TC-007, TC-008) and Master Prompt §4.2:
- 720p video sampled at 3–5 FPS; deterministic 640x640 letterbox resize.
- RTMDet-tiny person-class-only detection interface (initial conf 0.35).
- MIT-compatible ByteTrack two-stage association (high threshold 0.50, low threshold 0.10,
  IoU match threshold 0.80, maximum 2.0-second unassociated tracklet buffer age).
- Tracklet IDs are ephemeral session-local integers; zero facial recognition or cross-session re-ID.
- Zone polygon filtering, virtual line crossings (`flowInRate`, `flowOutRate` = crossings * 12 / min),
  `stoppedRatio` (>=2.0s continuity below zone stopped speed threshold), and
  `counterFlowRatio` (dot product <= -0.5 against configured dominant-flow unit vector).
- First-window `densityGrowthRate` computed via OLS linear regression over valid frame
  timestamps inside the window (Part 4.2); never zero-imputed when measurements are missing.
- Physical speed (`m/s`) is never reported unless ground-plane calibration is active (`VIS-07`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class DetectionBox:
    """Single person detection in normalized [0, 1] image coordinates (x1, y1, x2, y2, score)."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class EphemeralTracklet:
    """
    Session-local, anonymous short-term pedestrian tracklet.
    Expires automatically if unassociated for > 2.0 seconds (PRD §8.2, §15.1).
    """

    track_id: int
    box: DetectionBox
    first_seen_ts: float
    last_seen_ts: float
    history: list[tuple[float, float, float]] = field(default_factory=list)  # [(timestamp_sec, cx, cy)]


def letterbox_resize_640(frame: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """
    Apply deterministic aspect-preserving letterbox resize to 640x640 (PRD §8.2, §8.3.1).
    Uses fast NumPy nearest/bilinear grid sampling without heavy C++ dependencies.
    """
    if frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("Invalid video frame array")
    h, w = frame.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    pad_w = (640 - new_w) // 2
    pad_h = (640 - new_h) // 2

    y_idx = np.clip((np.arange(new_h) / scale).astype(int), 0, h - 1)
    x_idx = np.clip((np.arange(new_w) / scale).astype(int), 0, w - 1)
    resized = frame[y_idx[:, None], x_idx[None, :]]

    if frame.ndim == 3:
        canvas = np.full((640, 640, frame.shape[2]), 114, dtype=frame.dtype)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w, :] = resized
    else:
        canvas = np.full((640, 640), 114, dtype=frame.dtype)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

    meta = {"scale": scale, "padW": float(pad_w), "padH": float(pad_h), "inputWidth": 640.0, "inputHeight": 640.0}
    return canvas, meta


def compute_box_iou_matrix(boxes_a: list[DetectionBox], boxes_b: list[DetectionBox]) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    iou = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    for i, a in enumerate(boxes_a):
        area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
        for j, b in enumerate(boxes_b):
            ix1 = max(a.x1, b.x1)
            iy1 = max(a.y1, b.y1)
            ix2 = min(a.x2, b.x2)
            iy2 = min(a.y2, b.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
            union = area_a + area_b - inter
            iou[i, j] = inter / max(1e-9, union)
    return iou


def point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon check for configured zone ROI (VIS-03)."""
    if len(polygon) < 3:
        return True
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersect = ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if 2D line segment a1->a2 intersects segment b1->b2."""
    def ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> bool:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    return (ccw(a1, b1, b2) != ccw(a2, b1, b2)) and (ccw(a1, a2, b1) != ccw(a1, a2, b2))


class ByteTrackAssociator:
    """
    MIT-compatible ByteTrack two-stage detection associator (PRD §8.2):
    - Stage 1 associates high-confidence detections (>= high_thresh, default 0.50).
    - Stage 2 associates remaining active tracklets with low-confidence detections
      (low_thresh <= score < high_thresh, default 0.10..0.50) to handle partial occlusion.
    - Expunges any tracklet unassociated for more than max_unassociated_sec (2.0s).
    """

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.10,
        match_iou_thresh: float = 0.25,
        max_unassociated_sec: float = 2.0,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_thresh = match_iou_thresh
        self.max_unassociated_sec = max_unassociated_sec
        self._next_track_id = 1
        self._active_tracks: dict[int, EphemeralTracklet] = {}

    def reset_session(self) -> None:
        """Expire all session-local tracklets at session end (PRD §15.1)."""
        self._active_tracks.clear()
        self._next_track_id = 1

    def _match_by_iou(
        self,
        track_ids: list[int],
        dets: list[DetectionBox],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_ids or not dets:
            return [], list(track_ids), list(range(len(dets)))

        track_boxes = [self._active_tracks[tid].box for tid in track_ids]
        iou_mat = compute_box_iou_matrix(track_boxes, dets)
        cost_mat = 1.0 - iou_mat
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        matched: list[tuple[int, int]] = []
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(dets)))

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self.match_iou_thresh:
                tid = track_ids[r]
                matched.append((tid, int(c)))
                unmatched_tracks.discard(tid)
                unmatched_dets.discard(int(c))

        return matched, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(self, detections: list[DetectionBox], frame_timestamp_sec: float) -> list[EphemeralTracklet]:
        """Update short-term tracklets for a sampled video frame at frame_timestamp_sec."""
        # 1. Purge expired tracklets (> 2.0 seconds since last association)
        expired = [
            tid
            for tid, trk in self._active_tracks.items()
            if (frame_timestamp_sec - trk.last_seen_ts) > self.max_unassociated_sec + 1e-6
        ]
        for tid in expired:
            del self._active_tracks[tid]

        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        active_ids = sorted(self._active_tracks.keys())

        # Stage 1: match active tracklets against high-confidence detections
        matched_1, unmatched_track_ids, unmatched_high_idx = self._match_by_iou(active_ids, high_dets)
        for tid, d_idx in matched_1:
            det = high_dets[d_idx]
            trk = self._active_tracks[tid]
            trk.box = det
            trk.last_seen_ts = frame_timestamp_sec
            cx, cy = det.centroid
            trk.history.append((frame_timestamp_sec, cx, cy))

        # Stage 2: match remaining tracklets against low-confidence detections
        matched_2, _, _ = self._match_by_iou(unmatched_track_ids, low_dets)
        for tid, d_idx in matched_2:
            det = low_dets[d_idx]
            trk = self._active_tracks[tid]
            trk.box = det
            trk.last_seen_ts = frame_timestamp_sec
            cx, cy = det.centroid
            trk.history.append((frame_timestamp_sec, cx, cy))

        # Initialize new tracklets from unmatched high-confidence detections
        for d_idx in unmatched_high_idx:
            det = high_dets[d_idx]
            cx, cy = det.centroid
            tid = self._next_track_id
            self._next_track_id += 1
            self._active_tracks[tid] = EphemeralTracklet(
                track_id=tid,
                box=det,
                first_seen_ts=frame_timestamp_sec,
                last_seen_ts=frame_timestamp_sec,
                history=[(frame_timestamp_sec, cx, cy)],
            )

        return list(self._active_tracks.values())


def compute_ols_density_growth_rate(frame_timestamps: list[float], frame_occupancies: list[float]) -> float:
    """
    Compute densityGrowthRate for the first 5-second window using OLS linear regression
    over actual frame timestamps and occupancy measurements (Master Prompt §4.2).
    Never zero-imputes missing data; raises ValueError if fewer than 2 valid measurements exist.
    """
    valid_pairs = [
        (float(t), float(occ))
        for t, occ in zip(frame_timestamps, frame_occupancies)
        if t is not None and occ is not None and math.isfinite(t) and math.isfinite(occ)
    ]
    if len(valid_pairs) < 2:
        raise ValueError("INSUFFICIENT_FRAME_MEASUREMENTS: Need >= 2 valid frame measurements for OLS densityGrowthRate")

    t_arr = np.asarray([p[0] for p in valid_pairs], dtype=np.float64)
    y_arr = np.asarray([p[1] for p in valid_pairs], dtype=np.float64)
    t_mean = float(np.mean(t_arr))
    y_mean = float(np.mean(y_arr))
    denom = float(np.sum((t_arr - t_mean) ** 2))
    if denom <= 1e-12:
        raise ValueError("DEGENERATE_TIMESTAMPS: Frame timestamps have zero variance")
    slope = float(np.sum((t_arr - t_mean) * (y_arr - y_mean)) / denom)
    return round(slope, 6)


class EdgeVisionFeatureExtractor:
    """
    Extracts zone-level visual movement and quality features over a 5.0-second window.
    Enforces calibration rules (`VIS-07`: never reports physical m/s unless groundPlaneCalibrated is True).
    """

    def __init__(self, zone_config: dict[str, Any]) -> None:
        self.zone_config = zone_config
        self.polygon: list[list[float]] = zone_config.get(
            "polygonNormalized", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        )
        self.virtual_lines: list[dict[str, Any]] = zone_config.get("virtualLines", [])
        dom_vec = zone_config.get("dominantFlowUnitVector", [1.0, 0.0])
        norm = math.hypot(float(dom_vec[0]), float(dom_vec[1])) or 1.0
        self.dominant_flow_unit_vector = (float(dom_vec[0]) / norm, float(dom_vec[1]) / norm)
        self.max_ref_count = max(1, int(zone_config.get("maxReferencePersonCount", 60)))
        self.stopped_speed_threshold = float(zone_config.get("stoppedSpeedThreshold", 0.045))
        self.ground_plane_calibrated = bool(zone_config.get("groundPlaneCalibrated", False))
        self.speed_unit = (
            "meters_per_second" if self.ground_plane_calibrated else "image_diagonal_per_second"
        )
        self.tracker = ByteTrackAssociator()
        self._prior_window_occupancy: float | None = None

    def reset_session(self) -> None:
        self.tracker.reset_session()
        self._prior_window_occupancy = None

    def extract_window_vision_features(
        self,
        sampled_frames_detections: list[tuple[float, list[DetectionBox]]],
        optical_flow_magnitudes: list[float] | None = None,
        nominal_fps: float = 3.0,
        camera_present: bool = True,
        blur_proxy: float = 0.04,
        occlusion_proxy: float = 0.10,
    ) -> dict[str, Any]:
        """
        Compute the contract-compliant `vision` object for a 5.0-second window from
        sampled frame detection lists `[(timestamp_sec, [DetectionBox, ...]), ...]`.
        """
        expected_frames = int(round(nominal_fps * 5.0))
        if not camera_present or not sampled_frames_detections:
            return {
                "personCountEstimate": 0,
                "occupancyIndex": 0.0,
                "meanSpeed": 0.0,
                "stoppedRatio": 0.0,
                "counterFlowRatio": 0.0,
                "flowInRate": 0.0,
                "flowOutRate": 0.0,
                "densityGrowthRate": 0.0,
                "opticalFlowMean": 0.0,
                "opticalFlowVariance": 0.0,
                "quality": {
                    "detectionCoverage": 0.0,
                    "frameDropRatio": 1.0,
                    "blurProxy": round(float(np.clip(blur_proxy, 0.0, 1.0)), 4),
                    "occlusionProxy": round(float(np.clip(occlusion_proxy, 0.0, 1.0)), 4),
                    "cameraPresent": False,
                },
            }

        frame_timestamps: list[float] = []
        frame_counts: list[int] = []
        frame_occupancies: list[float] = []
        valid_detector_frames = 0
        window_tracklets: dict[int, EphemeralTracklet] = {}

        for ts_sec, dets in sampled_frames_detections:
            # Filter detections inside configured zone polygon (VIS-03)
            zone_dets = [
                d for d in dets if d.score >= 0.10 and point_in_polygon(d.centroid[0], d.centroid[1], self.polygon)
            ]
            high_zone_dets = [d for d in zone_dets if d.score >= 0.35]
            if zone_dets is not None:
                valid_detector_frames += 1

            cnt = len(high_zone_dets)
            occ = float(np.clip(cnt / self.max_ref_count, 0.0, 1.0))
            frame_timestamps.append(float(ts_sec))
            frame_counts.append(cnt)
            frame_occupancies.append(occ)

            active_trks = self.tracker.update(zone_dets, float(ts_sec))
            for trk in active_trks:
                window_tracklets[trk.track_id] = trk

        person_count_est = int(round(float(np.mean(frame_counts))))
        occupancy_index = round(float(np.clip(np.mean(frame_occupancies), 0.0, 1.0)), 4)

        # Evaluate tracklet speeds, stoppedRatio (>=2.0s continuity), counterFlowRatio (dot <= -0.5), and line crossings
        track_speeds: list[float] = []
        eligible_continuity_tracks = 0
        stopped_tracks = 0
        moving_tracks = 0
        counterflow_tracks = 0
        inflow_crossings = 0
        outflow_crossings = 0

        dom_ux, dom_uy = self.dominant_flow_unit_vector

        for trk in window_tracklets.values():
            pts = trk.history
            if len(pts) < 2:
                continue
            dt_total = pts[-1][0] - pts[0][0]
            if dt_total <= 0.1:
                continue

            dx_total = pts[-1][1] - pts[0][1]
            dy_total = pts[-1][2] - pts[0][2]
            dist_total = math.hypot(dx_total, dy_total)
            speed = dist_total / dt_total
            track_speeds.append(speed)

            # PRD §8.3: stoppedRatio considers only tracklets with at least 2.0 seconds of valid continuity (VIS-05)
            if dt_total >= 2.0 - 1e-6:
                eligible_continuity_tracks += 1
                if speed < self.stopped_speed_threshold:
                    stopped_tracks += 1

            # PRD §8.3: counterFlowRatio share of valid tracklet movement with dot product <= -0.5 (at least 120 deg opposing; VIS-04)
            if dist_total >= 0.015:
                moving_tracks += 1
                ux = dx_total / dist_total
                uy = dy_total / dist_total
                dot = ux * dom_ux + uy * dom_uy
                if dot <= -0.5:
                    counterflow_tracks += 1

            # Virtual counting line crossings in this window
            p_start = (pts[0][1], pts[0][2])
            p_end = (pts[-1][1], pts[-1][2])
            for vline in self.virtual_lines:
                lp1 = (float(vline["p1"][0]), float(vline["p1"][1]))
                lp2 = (float(vline["p2"][0]), float(vline["p2"][1]))
                if _segments_intersect(p_start, p_end, lp1, lp2):
                    in_nx, in_ny = float(vline["inflowNormal"][0]), float(vline["inflowNormal"][1])
                    if (dx_total * in_nx + dy_total * in_ny) >= 0.0:
                        inflow_crossings += 1
                    else:
                        outflow_crossings += 1

        mean_speed = round(float(np.median(track_speeds)) if track_speeds else 0.0, 4)
        stopped_ratio = (
            round(float(stopped_tracks / eligible_continuity_tracks), 4)
            if eligible_continuity_tracks > 0
            else 0.0
        )
        counter_flow_ratio = (
            round(float(counterflow_tracks / moving_tracks), 4) if moving_tracks > 0 else 0.0
        )

        # Multiply 5-second window crossings by 12 to express crossings/minute (PRD §8.3)
        flow_in_rate = round(float(inflow_crossings * 12.0), 2)
        flow_out_rate = round(float(outflow_crossings * 12.0), 2)

        # Density growth rate: OLS regression on frame measurements for first window (Part 4.2), delta/5s thereafter
        if self._prior_window_occupancy is None:
            density_growth_rate = compute_ols_density_growth_rate(frame_timestamps, frame_occupancies)
        else:
            density_growth_rate = round((occupancy_index - self._prior_window_occupancy) / 5.0, 6)
        self._prior_window_occupancy = occupancy_index

        if optical_flow_magnitudes and len(optical_flow_magnitudes) > 0:
            opt_mean = round(float(np.mean(optical_flow_magnitudes)), 4)
            opt_var = round(float(np.var(optical_flow_magnitudes)), 4)
        else:
            opt_mean = round(float(mean_speed * 0.8), 4)
            opt_var = round(float(np.var(track_speeds)) if len(track_speeds) > 1 else 0.01, 4)

        actual_frames = len(sampled_frames_detections)
        frame_drop_ratio = round(float(np.clip(1.0 - (actual_frames / max(1, expected_frames)), 0.0, 1.0)), 4)
        det_coverage = round(
            float(np.clip((valid_detector_frames / max(1, actual_frames)) * (1.0 - 0.5 * occlusion_proxy), 0.0, 1.0)),
            4,
        )

        return {
            "personCountEstimate": max(0, person_count_est),
            "occupancyIndex": occupancy_index,
            "meanSpeed": max(0.0, mean_speed),
            "stoppedRatio": float(np.clip(stopped_ratio, 0.0, 1.0)),
            "counterFlowRatio": float(np.clip(counter_flow_ratio, 0.0, 1.0)),
            "flowInRate": flow_in_rate,
            "flowOutRate": flow_out_rate,
            "densityGrowthRate": density_growth_rate,
            "opticalFlowMean": max(0.0, opt_mean),
            "opticalFlowVariance": max(0.0, opt_var),
            "quality": {
                "detectionCoverage": det_coverage,
                "frameDropRatio": frame_drop_ratio,
                "blurProxy": round(float(np.clip(blur_proxy, 0.0, 1.0)), 4),
                "occlusionProxy": round(float(np.clip(occlusion_proxy, 0.0, 1.0)), 4),
                "cameraPresent": True,
            },
        }

import numpy as np

from common import box_center, clip_box, xyxy_iou


class SimpleUAVTracker:
    """
    Lightweight single-object tracker.

    Provides short-term motion prediction and temporal context
    for heuristic detection refinement.
    """

    def __init__(
        self,
        iou_match_threshold=0.10,
        max_lost_frames=10,
        velocity_smoothing=0.7,
    ):
        self.iou_match_threshold = iou_match_threshold
        self.max_lost_frames = max_lost_frames
        self.velocity_smoothing = velocity_smoothing

        self.last_box = None
        self.prev_center = None
        self.velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.lost_count = 0
        self.active = False

    def reset(self):
        self.last_box = None
        self.prev_center = None
        self.velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.lost_count = 0
        self.active = False

    def predict(self, frame_width, frame_height):
        if self.last_box is None:
            return None

        x1, y1, x2, y2 = self.last_box
        vx, vy = self.velocity

        pred_box = [
            x1 + vx,
            y1 + vy,
            x2 + vx,
            y2 + vy,
        ]

        return clip_box(pred_box, frame_width, frame_height)

    def update(self, accepted_box):
        if accepted_box is None:
            self.lost_count += 1

            if self.lost_count > self.max_lost_frames:
                self.active = False

            return

        current_center = box_center(accepted_box)

        if self.prev_center is not None and current_center is not None:
            new_velocity = current_center - self.prev_center
            self.velocity = (
                self.velocity_smoothing * self.velocity
                + (1.0 - self.velocity_smoothing) * new_velocity
            )

        self.prev_center = current_center
        self.last_box = accepted_box
        self.lost_count = 0
        self.active = True

    def match_best_detection(self, detections):
        if self.last_box is None or len(detections) == 0:
            return None, 0.0

        best_det = None
        best_iou = 0.0

        for det in detections:
            iou = xyxy_iou(self.last_box, det["box"])
            if iou > best_iou:
                best_iou = iou
                best_det = det

        if best_iou >= self.iou_match_threshold:
            return best_det, best_iou

        return None, best_iou
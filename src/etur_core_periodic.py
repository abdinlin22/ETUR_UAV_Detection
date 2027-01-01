#!/usr/bin/env python3
"""Periodic-ROI comparator for the canonical ETUR implementation.

No confidence/uncertainty event drives the additional ROI call. Requests are
uniformly spaced along each evaluation video, and an unavailable tracker anchor
causes a request to be DEFERRED until a later eligible frame. Unlike the event
policy, this scheduler uses known sequence length: it is an offline matched-
quota DIAGNOSTIC, not a production online scheduler.

The shared heuristic refiner, tracker, crop geometry, acceptance conditions,
full-frame detection, and state update follow etur_core_budget.py. Periodic ROI
uses the CONSERVATIVE acceptance rule (ROI can replace an accepted full-frame
candidate), isolating the choice of ROI call time against Conservative ETUR.
"""
import math
from etur_core_budget import ETUR, ETURConfig, valid_box, best_box, crop_geometry, detect_crop
from common import xyxy_iou
from heuristic_refiner import apply_refinement_decision
from tracker_baseline import SimpleUAVTracker


class PeriodicQuotaETUR(ETUR):
    def __init__(self, model, config: ETURConfig, quota: int, total_frames: int):
        if int(quota) != quota or not (0 <= quota <= total_frames):
            raise ValueError('0 <= quota <= total_frames required')
        if total_frames <= 0:
            raise ValueError('total_frames must be positive')
        # conservative mode selects the same decision/ROI acceptance pathways
        super().__init__(model, config, mode='conservative_etur',
                         roi_budget_rate=1.0, burst_capacity=1.0)
        self.quota = int(quota)
        self.total_frames = int(total_frames)
        self.frame_index = 0
        self.used = 0
        self.deferred_frames = 0
        # Spaced uniformly over original frame slots, not over GT or detections.
        self.slots = [int(math.floor((j + 0.5) * total_frames / quota))
                      for j in range(quota)] if quota else []
        if len(set(self.slots)) != len(self.slots):
            raise AssertionError('Non-unique frame slots: quota too high')
        self.next_slot = 0

    def gap_reset(self):
        """On source index gap, reset ONLY tracker, not per-video periodic plan."""
        self.tracker = SimpleUAVTracker()

    def step(self, frame):
        c = self.config
        t = self.frame_index
        self.frame_index += 1
        self.frames_since_reset += 1
        if t >= self.total_frames:
            raise RuntimeError('More frames than declared in periodic plan')
        h, w = frame.shape[:2]
        yolo, yolo_conf = best_box(self.model, frame, c.imgsz, c.conf, c.device)
        tracker = self.tracker
        lost_before = tracker.lost_count
        anchor = tracker.predict(w, h) if lost_before <= c.max_age else None
        det = [{'box':yolo, 'conf':float(yolo_conf), 'cls':0}] if valid_box(yolo) else []
        d = self.policy.heuristic_refine(
            detections=det, tracker_pred_box=anchor,
            previous_box=tracker.last_box, image_quality={},
            lost_count=lost_before, history=[])
        action = d.get('decision','reject')
        base = apply_refinement_decision(d, det, anchor)
        if action == 'recover' and d.get('use_tracker_box',False):
            base = None
        reason = d.get('reason',action)
        eligible = valid_box(anchor) and lost_before < c.full_fallback_after
        low = (not valid_box(yolo)) or yolo_conf < c.low_conf
        mismatch = (valid_box(yolo) and valid_box(anchor)
                    and xyxy_iou(yolo,anchor) < c.iou_gate)
        lost = lost_before > 0

        # Become due at uniformly spaced fixed-frame slots, unrelated to YOLO
        # confidence, tracker disagreement or current classifier action.
        while self.next_slot < self.quota and self.slots[self.next_slot] <= t:
            self.next_slot += 1
        requested = self.next_slot > self.used
        roi_region = None
        roi_box = None
        roi_conf = 0.
        roi_call = 0
        roi_accepted = 0
        pred = base
        if requested and eligible:
            roi_region = crop_geometry(anchor,w,h,lost_before,c)
            if valid_box(roi_region):
                roi_box,roi_conf,called = detect_crop(self.model,frame,roi_region,c)
                roi_call = int(called)
                if called:
                    self.used += 1
                    self.roi_calls_since_reset += 1
                if called and valid_box(roi_box) and roi_conf >= c.safe_roi_conf and xyxy_iou(roi_box,anchor) >= c.safe_roi_iou:
                    # Match CONSERVATIVE ETUR's ROI acceptance/replacement gate.
                    pred = roi_box
                    roi_accepted = 1
                    reason = 'accept_roi_strong_and_consistent'
        if requested and not roi_call:
            self.deferred_frames += 1
        tracker.update(pred)
        if self.used > self.quota:
            raise AssertionError('Periodic ROI used more calls than quota')
        return {'pred':pred,'yolo_box':yolo,'yolo_conf':yolo_conf,
                'action':action,'reason':reason,'triggered':requested,
                'eligible':bool(eligible),'roi_call':roi_call,
                'roi_accepted':roi_accepted,'roi_conf':roi_conf,
                'roi_box':roi_box,'roi_region':roi_region,
                'flag_low_conf':bool(low), 'flag_tracker_mismatch':bool(mismatch),
                'flag_lost_count':bool(lost),'lost_before':lost_before}

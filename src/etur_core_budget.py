#!/usr/bin/env python3
"""Online ETUR core implementing detection refinement and ROI processing.

Combines YOLO detections, single-object tracking, deterministic heuristic
refinement, and ROI-based re-detection. The module contains inference and
tracker-state update logic; dataset ground truth and result aggregation
are handled by the evaluation scripts.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
from common import xyxy_iou
from tracker_baseline import SimpleUAVTracker
from heuristic_refiner import HeuristicRefiner, apply_refinement_decision


def valid_box(b):
    return b is not None and len(b) == 4 and all(np.isfinite(v) for v in b) and b[2] > b[0] and b[3] > b[1]


def best_box(model, image, imgsz, threshold, device):
    results = model.predict(source=image, imgsz=imgsz, conf=threshold,
                            device=device, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None, 0.0
    boxes = results[0].boxes
    scores = boxes.conf.detach().cpu().numpy()
    k = int(np.argmax(scores))
    return boxes.xyxy[k].detach().cpu().numpy().astype(float).tolist(), float(scores[k])


@dataclass(frozen=True)
class ETURConfig:
    imgsz: int = 640
    device: str = '0'
    conf: float = 0.25
    roi_conf: float = 0.20
    low_conf: float = 0.35
    iou_gate: float = 0.10
    max_age: int = 3
    full_fallback_after: int = 3
    roi_base_scale: float = 4.0
    roi_lost_scale: float = 2.0
    roi_max_scale: float = 10.0
    safe_roi_conf: float = 0.45
    safe_roi_iou: float = 0.10


def crop_geometry(box, width, height, lost, c: ETURConfig):
    if not valid_box(box):
        return None
    area_frac = ((box[2]-box[0])*(box[3]-box[1])) / max(1.,float(width*height))
    scale = c.roi_base_scale + lost*c.roi_lost_scale
    if area_frac < .001:
        scale = max(scale,6.)
    elif area_frac < .005:
        scale = max(scale,4.5)
    scale = min(scale,c.roi_max_scale)
    cx,cy = (box[0]+box[2])/2,(box[1]+box[3])/2
    bw,bh = (box[2]-box[0])*scale,(box[3]-box[1])*scale
    out = [max(0.,min(width-1.,cx-bw/2)), max(0.,min(height-1.,cy-bh/2)),
           max(0.,min(width-1.,cx+bw/2)), max(0.,min(height-1.,cy+bh/2))]
    return out if valid_box(out) else None


def detect_crop(model, image, region, c):
    if not valid_box(region):
        return None, 0., False
    h,w = image.shape[:2]
    x1,y1,x2,y2 = [int(round(v)) for v in region]
    x1 = max(0,min(w-1,x1)); x2=max(0,min(w-1,x2))
    y1 = max(0,min(h-1,y1)); y2=max(0,min(h-1,y2))
    if x2<=x1 or y2<=y1:
        return None,0.,False
    crop = image[y1:y2,x1:x2].copy()
    if not crop.size:
        return None,0.,False
    b, conf = best_box(model,crop,c.imgsz,c.roi_conf,c.device)
    if not valid_box(b):
        return None,conf,True
    return [b[0]+x1,b[1]+y1,b[2]+x1,b[3]+y1],conf,True


class ETUR:
    """One inference path, usable by either accuracy or benchmark loops.

    Modes:
      yolo_only: unrefined detector.
      no_roi: conservative structured baseline, no additional crop.
      conservative_etur: conservative structured baseline, ROI only on non-accept.
      confidence_only: confidence/missing trigger, post-ROI accept rule.
      full_uncertainty: low confidence OR tracker mismatch OR lost count trigger.
    """
    MODES = ('yolo_only','no_roi','conservative_etur','confidence_only','full_uncertainty')

    def __init__(self, model, config: ETURConfig, mode='conservative_etur', roi_budget_rate=1.0, burst_capacity=5.0):
        if mode not in self.MODES:
            raise ValueError(f'Unknown ETUR mode: {mode}')
        if not (0.0 <= roi_budget_rate <= 1.0):
            raise ValueError('roi_budget_rate must be in [0,1]')
        if burst_capacity < 1.0:
            raise ValueError('burst_capacity must be >= 1')
        self.roi_budget_rate = float(roi_budget_rate)
        self.burst_capacity = float(burst_capacity)
        self.model,self.config,self.mode = model,config,mode
        self.policy = HeuristicRefiner()
        self.reset()

    def reset(self):
        self.tracker = SimpleUAVTracker()
        self.budget_tokens = 0.0
        self.frames_since_reset = 0
        self.roi_calls_since_reset = 0

    def step(self, frame):
        """Run full-frame YOLO + optional crop and update tracker causally.

        Returns metadata for evaluation; NO ground-truth dependency.
        """
        c=self.config
        # Online token-bucket budget: accrue before detection and spend ONLY on actual crop inference.
        # With zero initial tokens, no more than floor(rate * frames) calls per reset segment.
        # Burst capacity allows up to N saved calls after a quiet interval.
        self.frames_since_reset += 1
        self.budget_tokens = min(self.burst_capacity, self.budget_tokens + self.roi_budget_rate)
        height,width=frame.shape[:2]
        yolo,yolo_conf=best_box(self.model,frame,c.imgsz,c.conf,c.device)
        if self.mode=='yolo_only':
            return {'pred':yolo,'yolo_box':yolo,'yolo_conf':yolo_conf,
                    'action':'yolo_only','reason':'yolo_only', 'triggered':False,
                    'eligible':False,'roi_call':0,'roi_accepted':0,
                    'roi_conf':0.,'roi_box':None,'roi_region':None,
                    'flag_low_conf':False,'flag_tracker_mismatch':False,
                    'flag_lost_count':False,'lost_before':0}

        tracker=self.tracker
        lost_before=tracker.lost_count
        anchor=tracker.predict(width,height) if lost_before<=c.max_age else None
        det = [{'box':yolo,'conf':float(yolo_conf),'cls':0}] if valid_box(yolo) else []
        d=self.policy.heuristic_refine(detections=det,tracker_pred_box=anchor,
                                      previous_box=tracker.last_box,
                                      image_quality={},lost_count=lost_before,history=[])
        action=d.get('decision','reject')
        base=apply_refinement_decision(d,det,anchor)
        if action=='recover' and d.get('use_tracker_box',False):
            base=None  # reject pure tracker propagation as in conservative baseline
        reason=d.get('reason',action)
        eligible=valid_box(anchor) and lost_before<c.full_fallback_after
        low=(not valid_box(yolo)) or yolo_conf<c.low_conf
        mismatch=(valid_box(yolo) and valid_box(anchor)
                  and xyxy_iou(yolo,anchor)<c.iou_gate)
        lost=lost_before>0
        if self.mode=='conservative_etur':
            triggered=action!='accept'
        elif self.mode=='confidence_only':
            triggered=low
        elif self.mode=='full_uncertainty':
            triggered=low or mismatch or lost
        else:
            triggered=False

        pred=base
        roi_region=None
        roi_box=None
        roi_conf=0.
        roi_call=0
        roi_accepted=0
        if eligible and triggered and self.budget_tokens >= 1.0 - 1e-9:
            roi_region=crop_geometry(anchor,width,height,lost_before,c)
            if valid_box(roi_region):
                roi_box,roi_conf,called=detect_crop(self.model,frame,roi_region,c)
                roi_call=int(called)
                if called:
                    self.budget_tokens -= 1.0
                    self.roi_calls_since_reset += 1
                if called and valid_box(roi_box) and roi_conf>=c.safe_roi_conf and xyxy_iou(roi_box,anchor)>=c.safe_roi_iou:
                    # For the temporal trigger ablation, an accepted YOLO may be
                    # replaced only with ROI confidence 0.10 higher.
                    can_replace = (self.mode=='conservative_etur' or action!='accept' or
                                   not valid_box(base) or roi_conf>=yolo_conf+0.10)
                    if can_replace:
                        pred=roi_box
                        roi_accepted=1
                        reason='accept_roi_strong_and_consistent'
        tracker.update(pred)
        return {'pred':pred,'yolo_box':yolo,'yolo_conf':yolo_conf,
                'action':action,'reason':reason,'triggered':bool(triggered),
                'eligible':bool(eligible),'roi_call':roi_call,'roi_accepted':roi_accepted,
                'roi_conf':roi_conf,'roi_box':roi_box,'roi_region':roi_region,
                'flag_low_conf':bool(low),'flag_tracker_mismatch':bool(mismatch),
                'flag_lost_count':bool(lost),'lost_before':lost_before}

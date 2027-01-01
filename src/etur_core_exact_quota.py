#!/usr/bin/env python3
"""Exact per-sequence ROI-call quota adapter for the existing ETUR budget core.

Keeps the canonical ETUR decision, ROI crop, acceptance and tracker update logic
unchanged. ROI is allowed on the *first K eligible triggered inference events*;
after K successful calls it is disabled for the remainder of the sequence.

This is a RETROSPECTIVE MATCHED-CALL DIAGNOSTIC, not a deployable scheduler:
K is precomputed from GT-blind unrestricted policy replays on the same videos.
"""
from etur_core_budget import ETUR as BudgetETUR, ETURConfig, valid_box


class ExactQuotaETUR(BudgetETUR):
    def __init__(self, model, config: ETURConfig, mode: str, quota: int):
        if int(quota) != quota or quota < 0:
            raise ValueError('quota must be a nonnegative integer')
        self.quota = int(quota)
        self.used = 0
        super().__init__(model, config, mode, roi_budget_rate=1.0, burst_capacity=1.0)

    def gap_reset(self):
        """Reset video tracker at a missing-frame boundary, retain sequence quota."""
        super().reset()

    def step(self, frame):
        if self.used < self.quota:
            # Make the next eligible trigger possible with zero intentional delay.
            self.roi_budget_rate = 1.0
            self.budget_tokens = 1.0
        else:
            self.roi_budget_rate = 0.0
            self.budget_tokens = 0.0
        out = super().step(frame)
        self.used += int(out['roi_call'])
        if self.used > self.quota:
            raise AssertionError('An exact-quota runner exceeded its allotted ROI calls')
        return out

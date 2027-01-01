from common import xyxy_iou


class HeuristicRefiner:
    """Deterministic confidence- and tracker-based detection refinement."""

    def __init__(
        self,
        high_conf=0.60,
        low_conf=0.25,
        tracker_iou_accept=0.10,
    ):
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.tracker_iou_accept = tracker_iou_accept

    def choose_best_detection(self, detections):
        if len(detections) == 0:
            return None
        return max(detections, key=lambda d: d["conf"])

    def refine(
        self,
        detections,
        tracker_pred_box,
        previous_box,
        image_quality,
        lost_count,
        history,
    ):
        best = self.choose_best_detection(detections)

        if best is None:
            if tracker_pred_box is not None and lost_count <= 2:
                return {
                    "decision": "recover",
                    "selected_detection_id": None,
                    "use_tracker_box": True,
                    "new_threshold": None,
                    "roi_scale": 1.8,
                    "reason": "no_detection_but_recent_tracker_prediction_available",
                }

            return {
                "decision": "reject",
                "selected_detection_id": None,
                "use_tracker_box": False,
                "new_threshold": None,
                "roi_scale": None,
                "reason": "no_detection_and_tracker_unreliable",
            }

        conf = float(best["conf"])
        box = best["box"]
        selected_id = detections.index(best)

        if conf >= self.high_conf:
            return {
                "decision": "accept",
                "selected_detection_id": selected_id,
                "use_tracker_box": False,
                "new_threshold": None,
                "roi_scale": None,
                "reason": "high_confidence_detection",
            }

        iou = (
            xyxy_iou(box, tracker_pred_box)
            if tracker_pred_box is not None
            else 0.0
        )

        if conf >= self.low_conf and iou >= self.tracker_iou_accept:
            return {
                "decision": "accept",
                "selected_detection_id": selected_id,
                "use_tracker_box": False,
                "new_threshold": None,
                "roi_scale": None,
                "reason": "medium_conf_temporally_consistent",
            }

        if (
            conf < self.low_conf
            and tracker_pred_box is not None
            and lost_count <= 2
        ):
            return {
                "decision": "recover",
                "selected_detection_id": None,
                "use_tracker_box": True,
                "new_threshold": 0.20,
                "roi_scale": 2.0,
                "reason": "low_confidence_recover_using_tracker",
            }

        return {
            "decision": "reject",
            "selected_detection_id": None,
            "use_tracker_box": False,
            "new_threshold": None,
            "roi_scale": None,
            "reason": "uncertain_detection_not_temporally_consistent",
        }


def apply_refinement_decision(decision, detections, tracker_pred_box):
    action = decision.get("decision", "reject")
    selected_id = decision.get("selected_detection_id", None)
    use_tracker_box = bool(decision.get("use_tracker_box", False))

    if action == "reject":
        return None

    if use_tracker_box and tracker_pred_box is not None:
        return tracker_pred_box

    if selected_id is not None:
        try:
            selected_id = int(selected_id)
            if 0 <= selected_id < len(detections):
                return detections[selected_id]["box"]
        except Exception:
            pass

    if action == "recover" and tracker_pred_box is not None:
        return tracker_pred_box

    if len(detections) > 0:
        best = max(detections, key=lambda d: d["conf"])
        return best["box"]

    return None

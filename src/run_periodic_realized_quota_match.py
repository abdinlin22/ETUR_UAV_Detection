#!/usr/bin/env python3
"""Exact four-way ROI-call comparison using Periodic ROI's REALIZED call counts.

The periodic baseline is not rerun. Its per-sequence TP/FP/FN and realized
ROI-call counts are read from periodic_by_sequence.csv. Confidence-only,
Conservative ETUR, and Full Uncertainty are replayed with exactly that many
ROI calls per original sequence, using ExactQuotaETUR.

This is a retrospective matched-call diagnostic. The quotas are derived from
the evaluated sequences and equal ROI counts do not imply equal latency/energy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from etur_core_budget import ETURConfig
from etur_core_exact_quota import ExactQuotaETUR
from run_etur_unified_gap import selected_sequences, rows_for_sequence, gtbox, score

ETUR_METHODS = ("confidence_only", "conservative_etur", "full_uncertainty")
ALL_METHODS = ("periodic_roi",) + ETUR_METHODS
COUNTS = ("frames", "TP", "FP", "FN", "TN", "roi_calls", "roi_accepted")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, help="YOLO26n best.pt used for the periodic run")
    p.add_argument("--prepared-root", required=True)
    p.add_argument("--periodic-by-sequence", required=True,
                   help="periodic_by_sequence.csv from the completed Periodic ROI run")
    p.add_argument("--periodic-config", required=True,
                   help="experiment_config.json from the same Periodic ROI run")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--reset-on-frame-gaps", action="store_true")
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    den = 2 * tp + fp + fn
    return float(2 * tp / den) if den else 0.0


def frame_iter(seq, a):
    previous = None
    for row, path in rows_for_sequence(seq, a):
        frame_idx = int(row["frame_idx"])
        gap = previous is not None and frame_idx != previous + 1
        if gap and not a.reset_on_frame_gaps:
            raise RuntimeError(
                f"Frame gap in {seq.name}: {previous}->{frame_idx}; "
                "use --reset-on-frame-gaps for MAV-VID."
            )
        previous = frame_idx
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Cannot decode image: {path}")
        yield row, image, gap


def load_periodic(path: Path, config_path: Path, sequences):
    d = pd.read_csv(path)
    required = {
        "fraction", "sequence", "method", "quota", "frames",
        "TP", "FP", "FN", "TN", "roi_calls", "roi_accepted"
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"Periodic CSV missing columns: {sorted(missing)}")
    d = d.copy()
    d["fraction"] = d["fraction"].astype(float)
    if set(d["method"].unique()) != {"periodic_roi"}:
        raise ValueError("Expected only method='periodic_roi' in periodic CSV")
    if d.duplicated(["fraction", "sequence"]).any():
        raise ValueError("Duplicate Periodic ROI rows for a fraction/sequence")
    if (d["roi_calls"].astype(int) < 0).any():
        raise ValueError("Negative realized ROI call count in Periodic CSV")
    if (d["roi_calls"].astype(int) > d["quota"].astype(int)).any():
        raise ValueError("Periodic realized calls exceed its planned quota")

    expected_sequences = {s.name for s in sequences}
    fractions = sorted(d["fraction"].unique().tolist())
    for fraction in fractions:
        subset = d[np.isclose(d["fraction"], fraction)]
        got = set(subset["sequence"].astype(str))
        if got != expected_sequences:
            raise ValueError(
                f"Periodic sequence mismatch at fraction={fraction}: "
                f"missing={expected_sequences-got}, extra={got-expected_sequences}"
            )

    config = json.loads(config_path.read_text())
    if config.get("checkpoints_match") is not True or config.get("config_match") is not True:
        raise ValueError("Periodic run did not record successful checkpoint/config matching.")
    if not config.get("current_checkpoint_sha256"):
        raise ValueError("Periodic config has no current_checkpoint_sha256.")
    return d, config, fractions


def summarize(by_sequence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fraction, method), g in by_sequence.groupby(["fraction", "method"], sort=True):
        totals = g[list(COUNTS)].sum()
        tp, fp, fn = (int(totals[k]) for k in ("TP", "FP", "FN"))
        frames = int(totals["frames"])
        roi_calls = int(totals["roi_calls"])
        rows.append({
            "fraction": float(fraction),
            "method": method,
            "sequences": int(g["sequence"].nunique()),
            "frames": frames,
            "TP": tp, "FP": fp, "FN": fn, "TN": int(totals["TN"]),
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": f1_from_counts(tp, fp, fn),
            "roi_calls": roi_calls,
            "roi_call_ratio": roi_calls / max(1, frames),
            "roi_accepted": int(totals["roi_accepted"]),
        })
    return pd.DataFrame(rows)


def paired_bootstrap(by_sequence: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    if reps <= 0:
        return pd.DataFrame()
    comparisons = [
        ("conservative_etur", "periodic_roi"),
        ("confidence_only", "periodic_roi"),
        ("full_uncertainty", "periodic_roi"),
        ("conservative_etur", "full_uncertainty"),
        ("conservative_etur", "confidence_only"),
        ("full_uncertainty", "confidence_only"),
    ]
    output = []
    rng = np.random.default_rng(seed)
    for fraction, group in by_sequence.groupby("fraction", sort=True):
        seqs = sorted(group["sequence"].unique())
        n = len(seqs)
        arrays = {}
        for method in ALL_METHODS:
            method_rows = group[group["method"] == method].set_index("sequence").reindex(seqs)
            if method_rows[["TP", "FP", "FN"]].isna().any().any():
                raise ValueError(f"Incomplete paired sequence records: {fraction}/{method}")
            arrays[method] = method_rows[["TP", "FP", "FN"]].to_numpy(dtype=np.int64)

        draws = rng.integers(0, n, size=(reps, n))
        for method, reference in comparisons:
            a = arrays[method]
            b = arrays[reference]
            a_sum = a[draws].sum(axis=1)
            b_sum = b[draws].sum(axis=1)
            a_den = 2 * a_sum[:, 0] + a_sum[:, 1] + a_sum[:, 2]
            b_den = 2 * b_sum[:, 0] + b_sum[:, 1] + b_sum[:, 2]
            a_f1 = np.divide(
                2 * a_sum[:, 0], a_den,
                out=np.zeros(reps, dtype=float), where=a_den > 0
            )
            b_f1 = np.divide(
                2 * b_sum[:, 0], b_den,
                out=np.zeros(reps, dtype=float), where=b_den > 0
            )
            delta = a_f1 - b_f1
            observed = (
                f1_from_counts(*a.sum(axis=0)) -
                f1_from_counts(*b.sum(axis=0))
            )
            output.append({
                "fraction": float(fraction),
                "method": method,
                "reference": reference,
                "delta_f1": observed,
                "ci95_low": float(np.percentile(delta, 2.5)),
                "ci95_high": float(np.percentile(delta, 97.5)),
                "sequences": n,
                "bootstrap_reps": reps,
            })
    return pd.DataFrame(output)


def main():
    a = parse_args()
    checkpoint = Path(a.model).resolve()
    periodic_csv = Path(a.periodic_by_sequence).resolve()
    periodic_config_path = Path(a.periodic_config).resolve()
    prepared_root = Path(a.prepared_root).resolve()
    outdir = Path(a.out_dir)

    for required_path in (checkpoint, periodic_csv, periodic_config_path, prepared_root):
        if not required_path.exists():
            raise FileNotFoundError(required_path)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    periodic_hash = json.loads(periodic_config_path.read_text()).get("current_checkpoint_sha256")
    current_hash = sha256_file(checkpoint)
    if current_hash != periodic_hash:
        raise ValueError(
            "Checkpoint SHA256 mismatch with Periodic ROI run. "
            f"periodic={periodic_hash}, current={current_hash}"
        )

    # Load Periodic run config and reproduce its exact ETURConfig values.
    periodic_config_raw = json.loads(periodic_config_path.read_text())
    method_config = periodic_config_raw.get("method_config")
    if not isinstance(method_config, dict):
        raise ValueError("Periodic experiment_config.json has no method_config dictionary.")
    config = ETURConfig(**method_config)

    # Namespace expected by selected_sequences() and rows_for_sequence().
    a.prepared_root = str(prepared_root)
    a.include_seqs = periodic_config_raw.get("include_seqs")
    a.max_sequences = int(periodic_config_raw.get("max_sequences") or 0)
    a.max_frames_per_seq = int(periodic_config_raw.get("max_frames_per_seq") or 0)
    a.imgsz = int(method_config["imgsz"])
    a.device = str(method_config["device"])
    a.conf = float(method_config["conf"])
    a.roi_conf = float(method_config["roi_conf"])
    a.low_conf = float(method_config["low_conf"])
    a.iou_gate = float(method_config["iou_gate"])
    a.iou = float(periodic_config_raw["iou"])
    a.max_age = int(method_config["max_age"])
    a.full_fallback_after = int(method_config["full_fallback_after"])
    a.roi_base_scale = float(method_config["roi_base_scale"])
    a.roi_lost_scale = float(method_config["roi_lost_scale"])
    a.roi_max_scale = float(method_config["roi_max_scale"])
    a.safe_roi_conf = float(method_config["safe_roi_conf"])
    a.safe_roi_iou = float(method_config["safe_roi_iou"])

    recorded_gap_reset = bool(periodic_config_raw.get("reset_on_frame_gaps", False))
    if a.reset_on_frame_gaps != recorded_gap_reset:
        raise ValueError(
            f"--reset-on-frame-gaps={a.reset_on_frame_gaps} differs from Periodic run "
            f"({recorded_gap_reset}). Use the same setting."
        )

    sequences = selected_sequences(a)
    periodic, periodic_config, fractions = load_periodic(
        periodic_csv, periodic_config_path, sequences
    )

    # Confirm the prepared root corresponds to the recorded Periodic experiment.
    recorded_root = Path(periodic_config_raw["prepared_root"])
    if not recorded_root.is_absolute():
        recorded_root = (Path.cwd() / recorded_root).resolve()
    if recorded_root != prepared_root:
        raise ValueError(
            f"Prepared-root mismatch: periodic={recorded_root}, current={prepared_root}"
        )

    # Verify each periodic row's frame count against the actual manifest.
    frame_counts = {
        seq.name: sum(1 for _ in rows_for_sequence(seq, a))
        for seq in sequences
    }
    for row in periodic.itertuples(index=False):
        if int(row.frames) != frame_counts[str(row.sequence)]:
            raise ValueError(
                f"Frame count mismatch for {row.sequence}: periodic={row.frames}, "
                f"manifest={frame_counts[str(row.sequence)]}"
            )

    print("Checkpoint SHA256 verified:", current_hash)
    print("Periodic quotas will be the REALIZED ROI calls, not planned quotas.")
    print("Fractions:", fractions)
    print("Sequences:", len(sequences))

    model = YOLO(str(checkpoint))
    results = []
    audit = []

    for fraction in fractions:
        frac_rows = periodic[np.isclose(periodic["fraction"], fraction)]
        for seq_idx, seq in enumerate(sequences, 1):
            p_row = frac_rows[frac_rows["sequence"].astype(str) == seq.name].iloc[0]
            quota = int(p_row["roi_calls"])
            planned_quota = int(p_row["quota"])
            print(
                f"[fraction={fraction:.2f} {seq_idx}/{len(sequences)}] "
                f"{seq.name}: realized periodic quota K={quota} "
                f"(original planned={planned_quota})",
                flush=True,
            )

            # Re-run the three ETUR policies using the exact realized Periodic call count.
            runners = {
                method: ExactQuotaETUR(model, config, method, quota)
                for method in ETUR_METHODS
            }
            counts = {
                method: {key: 0 for key in COUNTS}
                for method in ETUR_METHODS
            }

            for row, image, gap in frame_iter(seq, a):
                if gap:
                    for runner in runners.values():
                        runner.gap_reset()
                gt = gtbox(row)
                exists = int(row["exists"]) == 1
                for method, runner in runners.items():
                    output = runner.step(image)
                    tp, fp, fn, tn, _ = score(output["pred"], gt, exists, a.iou)
                    c = counts[method]
                    c["frames"] += 1
                    c["TP"] += tp
                    c["FP"] += fp
                    c["FN"] += fn
                    c["TN"] += tn
                    c["roi_calls"] += int(output["roi_call"])
                    c["roi_accepted"] += int(output["roi_accepted"])

            # Add the existing Periodic row, retaining its measured metrics.
            periodic_record = {
                "fraction": float(fraction),
                "sequence": seq.name,
                "method": "periodic_roi",
                "quota": quota,
                "planned_periodic_quota": planned_quota,
                **{key: int(p_row[key]) for key in COUNTS},
            }
            results.append(periodic_record)

            # Add exact-quota ETUR rows and audit every method against Periodic.
            for method, c in counts.items():
                used = int(runners[method].used)
                matched = (int(c["roi_calls"]) == quota == used)
                audit.append({
                    "fraction": float(fraction),
                    "sequence": seq.name,
                    "method": method,
                    "periodic_realized_quota": quota,
                    "planned_periodic_quota": planned_quota,
                    "actual_roi_calls": int(c["roi_calls"]),
                    "runner_used": used,
                    "matched": bool(matched),
                    "shortfall": max(0, quota - int(c["roi_calls"])),
                })
                if not matched:
                    raise RuntimeError(
                        f"Exact four-way match FAILED: {seq.name}/{method}, "
                        f"Periodic K={quota}, ETUR calls={c['roi_calls']}, used={used}. "
                        "Do not report this run as matched."
                    )
                results.append({
                    "fraction": float(fraction),
                    "sequence": seq.name,
                    "method": method,
                    "quota": quota,
                    "planned_periodic_quota": planned_quota,
                    **c,
                })

            audit.append({
                "fraction": float(fraction),
                "sequence": seq.name,
                "method": "periodic_roi",
                "periodic_realized_quota": quota,
                "planned_periodic_quota": planned_quota,
                "actual_roi_calls": quota,
                "runner_used": quota,
                "matched": True,
                "shortfall": 0,
            })

    by = pd.DataFrame(results)
    audit_df = pd.DataFrame(audit)

    # Strict four-way equality check for every sequence and fraction.
    for (fraction, sequence), group in by.groupby(["fraction", "sequence"]):
        if len(group) != len(ALL_METHODS):
            raise RuntimeError(
                f"Expected {len(ALL_METHODS)} methods for {sequence}/{fraction}, got {len(group)}"
            )
        if group["roi_calls"].nunique() != 1:
            raise RuntimeError(
                f"ROI call mismatch for {sequence}/{fraction}: "
                f"{group[['method', 'roi_calls']].to_dict('records')}"
            )

    summary = summarize(by)
    bootstrap = paired_bootstrap(by, a.bootstrap_reps, a.seed)

    by.to_csv(outdir / "four_way_by_sequence.csv", index=False)
    summary.to_csv(outdir / "four_way_summary.csv", index=False)
    bootstrap.to_csv(outdir / "four_way_bootstrap.csv", index=False)
    audit_df.to_csv(outdir / "quota_audit.csv", index=False)

    metadata = {
        "model": str(checkpoint),
        "checkpoint_sha256": current_hash,
        "prepared_root": str(prepared_root),
        "periodic_by_sequence": str(periodic_csv),
        "periodic_config": str(periodic_config_path),
        "fractions": fractions,
        "methods": list(ALL_METHODS),
        "method_config": asdict(config),
        "matched_cost_definition": (
            "Exact ROI inference count per original sequence. The quota for each "
            "sequence/fraction is the realized roi_calls count of the completed "
            "Periodic ROI baseline; the three ETUR policies are causally replayed "
            "with ExactQuotaETUR at that same quota."
        ),
        "quota_selection": (
            "Retrospective, per-sequence quotas taken from Periodic ROI realized calls; "
            "not a deployable online budget policy."
        ),
        "limitations": [
            "Quotas are derived from the evaluated sequences and Periodic ROI replay.",
            "Equal ROI call counts do not imply equal crop sizes, latency, or energy.",
            "Periodic ROI uses its recorded uniform frame-selection rule and Conservative ROI acceptance.",
            "The three ETUR policies retain their own trigger and ROI acceptance logic.",
            "Paired sequence bootstrap intervals are exploratory and unadjusted for multiple comparisons.",
            "This is a retrospective matched-call diagnostic, not an independently calibrated deployment scheduler."
        ],
        "bootstrap_reps": a.bootstrap_reps,
        "seed": a.seed,
        "exact_match_verified": True,
    }
    (outdir / "experiment_config.json").write_text(json.dumps(metadata, indent=2))

    print("\nPASS: EXACT ROI CALL COUNTS MATCHED PER SEQUENCE AND FRACTION FOR ALL FOUR POLICIES.")
    print(summary[[
        "fraction", "method", "sequences", "frames", "f1", "roi_calls", "roi_call_ratio"
    ]].to_string(index=False))
    print("\nPaired bootstrap:")
    print(bootstrap.to_string(index=False))
    print("\nSaved outputs to:", outdir.resolve())


if __name__ == "__main__":
    main()

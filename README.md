# ETUR: UAV Detection Research Code

ETUR is a stateful video-detection refinement pipeline for small
unmanned aerial vehicles (UAVs). It runs a YOLO detector on every full
frame and conditionally invokes the same detector on a tracker-centred
region of interest (ROI). A deterministic decision layer uses detector
confidence, detector--tracker mismatch, and recent target-loss state to
accept, reject, or request local re-detection.

The implementation is deterministic and does **not** use an LLM or an
external language model.

## Repository structure

``` text
.
├── configs/
│   ├── data_anti_uav.yaml
│   └── data_anti_uav_yolo26.yaml
├── src/
│   ├── analyze_etur_full_sequence_divergence.py
│   ├── analyze_etur_size_strata.py
│   ├── analyze_etur_temporal_attribution.py
│   ├── audit_mavvid_gt.py
│   ├── common.py
│   ├── convert_dut_anti_uav_to_yolo.py
│   ├── etur_core.py
│   ├── etur_core_budget.py
│   ├── etur_core_exact_quota.py
│   ├── etur_core_periodic.py
│   ├── heuristic_refiner.py
│   ├── prepare_dut_tracking.py
│   ├── prepare_mavvid_for_etur_v2.py
│   ├── run_etur_unified_gap.py
│   ├── run_exact_matched_roi.py
│   ├── run_periodic_realized_quota_match.py
│   ├── run_periodic_roi_baseline.py
│   ├── tracker_baseline.py
│   ├── train_yolo.py
│   └── verify_exact_roi_results.py
├── .gitignore
├── requirements.txt
└── README.md
```

Datasets, model weights, generated outputs, virtual environments, and
deployment artifacts are not included. Obtain or generate them
separately.

## Method

For each frame, ETUR:

1.  Runs full-frame YOLO detection.
2.  Updates a lightweight temporal tracker.
3.  Applies a deterministic refinement decision based on confidence,
    detector--tracker agreement, and recent target loss.
4.  When triggered, crops a tracker-centred ROI and runs the same
    detector on that crop.
5.  Accepts an ROI detection only if it passes the configured confidence
    and spatial-consistency checks.
6.  Updates the tracker using the selected output.

The canonical online implementation is `src/etur_core.py`. The principal
policies exposed by the unified evaluator are:

  -----------------------------------------------------------------------
  Policy                              Description
  ----------------------------------- -----------------------------------
  `yolo_only`                         Full-frame detector output without
                                      ETUR refinement.

  `no_roi`                            Temporal decision/refinement
                                      without an additional ROI detector
                                      call.

  `confidence_only`                   ROI triggering based on the
                                      confidence signal.

  `conservative_etur`                 Conservative event-triggered ROI
                                      recovery.

  `full_uncertainty`                  Broader trigger policy using the
                                      implemented uncertainty signals.
  -----------------------------------------------------------------------

Budgeted and periodic comparison logic is separated into
`etur_core_budget.py`, `etur_core_exact_quota.py`, and
`etur_core_periodic.py`.

## Datasets and preparation

The repository contains preparation scripts and YAML configurations, not
the datasets. Follow the original dataset terms when accessing or
redistributing data.

### DUT Anti-UAV detection data

Convert Pascal VOC XML annotations to YOLO format:

``` bash
python src/convert_dut_anti_uav_to_yolo.py \
    --raw-root datasets/anti_uav/raw \
    --out-root datasets/anti_uav_yolo \
    --splits train val test \
    --class-id 0 \
    --copy-images
```

Optional flags: - `--empty-label-for-missing`: create an empty YOLO
label when an annotation is missing. Use only if this matches the
dataset's annotation semantics. - `--skip-difficult`: skip objects
marked `difficult=1`.

Expected output layout:

``` text
datasets/anti_uav_yolo/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

### DUT Anti-UAV tracking data

Prepare tracking sequences and their `gt.csv` manifests:

``` bash
python src/prepare_dut_tracking.py \
    --raw-root datasets/anti_uav_tracking/raw \
    --out-root datasets/anti_uav_tracking/prepared \
    --bbox-format xywh
```

If automatic folder detection fails, provide `--img-root` and
`--gt-root`. Use `--copy-frames` if symbolic links are unsuitable. Frame
indices start at 1 by default; `--zero-index` starts them at 0.

### MAV-VID

First inspect the source layout without writing data:

``` bash
python src/prepare_mavvid_for_etur_v2.py \
    --source-root datasets/mavvid_raw \
    --split val \
    --inspect-only
```

Prepare the validation split:

``` bash
python src/prepare_mavvid_for_etur_v2.py \
    --source-root datasets/mavvid_raw \
    --split val \
    --out-root datasets/mavvid_etur/prepared \
    --storage symlink
```

Use `--storage copy` when symlinks are unsuitable, and `--overwrite`
only when intentionally rebuilding existing sequences. The source root
must contain the requested split. Missing labels must not automatically
be interpreted as negative frames.

**Frame-index gaps:** if source frame-index gaps are intentionally
retained, use `--allow-frame-gaps` during preparation and
`--reset-on-frame-gaps` in applicable evaluation and replay commands.
The evaluator resets temporal state at non-consecutive frame indices.

Audit the prepared MAV-VID data:

``` bash
python src/audit_mavvid_gt.py \
    --prepared-root datasets/mavvid_etur/prepared \
    --out-dir outputs/mavvid_gt_audit
```

The audit checks manifest structure, frame-index order and gaps, image
paths and decoding, target-presence flags, and bounding-box validity. It
also creates sampled GT contact sheets. Human visual inspection is still
required; the audit does not prove every annotation is correct.

## Installation

Use a Python environment with a PyTorch build compatible with the
machine's CUDA environment.

``` bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On Windows, activate with:

``` powershell
.venv\Scripts\Activate.ps1
```

If the installed PyTorch package does not match the machine's CUDA
runtime, install the appropriate PyTorch build for that machine. Dataset
files and model weights are not distributed with this repository.

## Dataset configuration

The YAML files define the single `uav` class and the YOLO
train/validation/test image paths:

-   `configs/data_anti_uav.yaml`
-   `configs/data_anti_uav_yolo26.yaml`

Before training, check that the `path` value in the selected YAML
resolves to the local YOLO-format dataset root. Do not commit
machine-specific absolute paths.

## Detector training

`src/train_yolo.py` supports configurable model, data YAML, epochs,
image size, batch size, device, run name, and output project. Defaults
are YOLO11n, 100 epochs, 640-pixel input, batch size 16, AdamW, initial
learning rate `0.001`, weight decay `0.0005`, four workers, and patience
20. Augmentation settings are defined in the script.

YOLO11n example:

``` bash
python src/train_yolo.py \
    --data configs/data_anti_uav.yaml \
    --model yolo11n.pt \
    --epochs 100 --imgsz 640 --batch 16 --device 0 \
    --name yolo11n_anti_uav --project outputs/runs
```

YOLO26n example (ensure the YAML dataset path is valid first):

``` bash
python src/train_yolo.py \
    --data configs/data_anti_uav_yolo26.yaml \
    --model yolo26n.pt \
    --epochs 100 --imgsz 640 --batch 16 --device 0 \
    --name yolo26n_anti_uav --project outputs/runs
```

Use the checkpoint path actually produced by the training run, typically
under `outputs/runs/<run-name>/weights/best.pt`.

## Unified ETUR evaluation

`src/run_etur_unified_gap.py` is the main evaluation entry point.
Accuracy and core-pipeline latency are measured through the same
`ETUR.step()` implementation.

DUT example:

``` bash
python src/run_etur_unified_gap.py \
    --model outputs/runs/yolo11n_anti_uav/weights/best.pt \
    --prepared-root datasets/anti_uav_tracking/prepared \
    --out-dir outputs/etur_yolo11n_dut \
    --mode both --device 0 \
    --methods yolo_only no_roi conservative_etur confidence_only full_uncertainty
```

MAV-VID example (include the gap-reset option if prepared sequences
retain frame-index gaps):

``` bash
python src/run_etur_unified_gap.py \
    --model outputs/runs/yolo11n_anti_uav/weights/best.pt \
    --prepared-root datasets/mavvid_etur/prepared \
    --out-dir outputs/etur_yolo11n_mavvid \
    --mode both --device 0 --reset-on-frame-gaps \
    --methods yolo_only no_roi conservative_etur confidence_only full_uncertainty
```

`--mode` accepts `accuracy`, `benchmark`, or `both`. `--include-seqs`,
`--max-sequences`, and `--max-frames-per-seq` are available for
intentional subsets and smoke tests; subset results must not be reported
as full-sequence results.

Benchmark mode performs untimed warm-up steps (20 by default) and times
the canonical `ETUR.step()` call with device synchronization. Image
decoding and ground-truth scoring are excluded. Reported FPS is
therefore core-pipeline throughput, not camera-to-output throughput.

Typical outputs: - `accuracy_frame_level.csv` - `accuracy_summary.csv` -
`accuracy_by_sequence.csv` - `accuracy_bootstrap.csv` -
`benchmark_frame_level.csv` - `benchmark_summary.csv` -
`experiment_config.json`

The exact files depend on the selected mode.


## Strong tracking baselines

We compare the detector-only baseline against two established
tracking-by-detection methods: ByteTrack and BoT-SORT.

The evaluation covers all 20 Anti-UAV tracking sequences
(24,804 frames), using an input resolution of 640, confidence
threshold of 0.25, and IoU threshold of 0.50.

These archived results use the original YOLOv11n detector
experiment. YOLO26n experiments are separate evaluations of
the proposed methods with a newer detector and are not included
in this table.

### Results

| Method | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO-only | 19,169 | 2,236 | 3,049 | 2,197 | 0.8955 | 0.8628 | 0.8788 |
| ByteTrack | 19,038 | 2,367 | 3,180 | 2,197 | 0.8894 | 0.8569 | 0.8728 |
| BoT-SORT | 19,254 | 2,151 | 2,964 | 2,197 | 0.8995 | 0.8666 | **0.8827** |

The size-stratified analysis covers 22,218 target-present frames.
The 2,586 target-absent frames are excluded from size categories.

### Running the experiment

```bash
python src/run_tracking_strong_baselines.py \
    --model PATH/TO/yolo11n_best.pt \
    --prepared-root datasets/anti_uav_tracking/prepared \
    --raw-root datasets/anti_uav_tracking/raw/img \
    --out-dir results/strong_tracking_baselines \
    --imgsz 640 \
    --device 0 \
    --conf 0.25 \
    --iou 0.50
```

The script evaluates YOLO-only, ByteTrack, and BoT-SORT and
exports frame-level, summary, and target-size-stratified CSV files.

### Output files

- `tracking_baseline_frame_level.csv`
- `tracking_baseline_summary.csv`
- `tracking_baseline_by_size.csv`
- `experiment_metadata.json`

**Checkpoint provenance:** These are archived results from the
original detector-baseline experiments. The available YOLOv11n
checkpoint candidate is documented in the experiment metadata,
but its identity as the exact checkpoint used for this historical
evaluation has not been independently verified. Do not treat the
candidate checkpoint as a verified reproduction of these results.

## ROI-call budget experiments

These experiments compare policies under controlled ROI-call counts.
They are retrospective diagnostics based on the evaluated sequences, not
independently calibrated online scheduling policies.

### Exact matched-call ETUR

``` bash
python src/run_exact_matched_roi.py \
    --model PATH/TO/best.pt \
    --prepared-root PATH/TO/prepared_dataset \
    --out-dir outputs/exact_roi_experiment \
    --fractions 0.5 1.0 --device 0
```

Add `--reset-on-frame-gaps` when required. The default fractions are 0.5
and 1.0. The script obtains unrestricted per-sequence ROI-call counts,
derives a quota from the minimum count among the compared policies,
replays each policy under that quota, and verifies the realized calls
per sequence.

Typical outputs: - `unrestricted_roi_profile.csv` -
`exact_roi_quota_plan.csv` - `exact_roi_by_sequence.csv` -
`exact_roi_summary.csv` - `exact_roi_bootstrap.csv` -
`experiment_config.json`

The quotas are derived from the evaluation videos. This is a
retrospective matched-call diagnostic, not a deployable online budget
policy. Equal ROI-call counts do not imply equal latency, energy, or
hardware cost.

### Periodic ROI versus exact-matched ETUR

This script consumes a completed exact-matched experiment. Keep the
checkpoint, prepared data, and method configuration identical:

``` bash
python src/run_periodic_roi_baseline.py \
    --model PATH/TO/best.pt \
    --prepared-root PATH/TO/prepared_dataset \
    --matched-root outputs/exact_roi_experiment \
    --out-dir outputs/periodic_roi_experiment \
    --device 0
```

Use `--allow-relocated-checkpoint` only if the original checkpoint path
recorded in the metadata no longer exists and the supplied checkpoint is
confirmed to be the identical weights file.

Outputs include `periodic_by_sequence.csv`, `periodic_summary.csv`,
`quota_audit.csv`, and `experiment_config.json`. Four-way matched-cost
summaries are produced only when every sequence meets its quota;
otherwise the script withholds that inference.

### Match ETUR to Periodic ROI's realized calls

This separate script reads a completed Periodic ROI run and replays the
three ETUR policies at exactly the realized per-sequence call counts.
The periodic baseline itself is not rerun.

``` bash
python src/run_periodic_realized_quota_match.py \
    --model PATH/TO/the_periodic_run_best.pt \
    --prepared-root PATH/TO/prepared_dataset \
    --periodic-by-sequence PATH/TO/periodic_by_sequence.csv \
    --periodic-config PATH/TO/experiment_config.json \
    --out-dir outputs/periodic_realized_quota_match
```

Typical outputs are `four_way_by_sequence.csv`, `four_way_summary.csv`,
`four_way_bootstrap.csv`, `quota_audit.csv`, and
`experiment_config.json`. This is also a retrospective matched-call
diagnostic.

## Secondary analyses

### Target-size stratification

This descriptive analysis joins the unified accuracy frame-level CSV to
the prepared GT manifests. It does not run inference or modify labels.

``` bash
python src/analyze_etur_size_strata.py \
    --accuracy-csv PATH/TO/accuracy_frame_level.csv \
    --prepared-root PATH/TO/prepared_dataset \
    --out-dir outputs/size_stratification
```

Outputs include `size_stratified_frame_level.csv`,
`size_stratified_summary.csv`, `size_stratified_by_sequence.csv`, and
`size_stratification_audit.json`. Size bins describe the evaluated data;
they do not create a new test split.

### Temporal trigger attribution

The script supports `csv` analysis of saved results and `replay`
analysis using the model and prepared frames.

CSV mode:

``` bash
python src/analyze_etur_temporal_attribution.py \
    --mode csv \
    --reference-csv PATH/TO/accuracy_frame_level.csv \
    --out-dir outputs/temporal_attribution
```

Replay mode:

``` bash
python src/analyze_etur_temporal_attribution.py \
    --mode replay \
    --reference-csv PATH/TO/accuracy_frame_level.csv \
    --prepared-root PATH/TO/prepared_dataset \
    --model PATH/TO/best.pt \
    --out-dir outputs/temporal_attribution_replay --device 0
```

In replay mode, the alternative trigger is tested on a clone of the
tracker state immediately before the target frame. The normal
trajectories remain independent. This estimates a one-step same-state
effect, not the full long-horizon effect of replacing one policy with
another.

### Full-sequence state divergence

``` bash
python src/analyze_etur_full_sequence_divergence.py \
    --model PATH/TO/best.pt \
    --prepared-root PATH/TO/prepared_dataset \
    --reference-csv PATH/TO/accuracy_frame_level.csv \
    --out-dir outputs/full_sequence_divergence --device 0
```

This audit tracks the first output/state divergence and subsequent
divergence episodes during complete policy rollouts. Ground truth is
used to score and interpret outputs, not to select policy actions. This
is a longitudinal diagnostic, not an isolated causal attribution of an
individual uncertainty signal.

### Exact ROI result verification

``` bash
python src/verify_exact_roi_results.py PATH/TO/exact_roi_experiment
```

## Reproducibility notes

-   Keep checkpoint, dataset, sequence selection, frame-gap handling,
    image size, thresholds, and method parameters fixed when comparing
    policies.
-   Preserve each run's `experiment_config.json` with its CSV outputs.
-   Use full-sequence runs for reported benchmark results. Smoke tests
    and partial runs are for debugging.
-   Use the same checkpoint and configuration when a script explicitly
    requires a previous experiment as input.
-   ROI-call rate measures additional detector workload; it is not a
    direct latency or energy measurement.
-   Equal ROI-call counts do not imply equal hardware latency.
-   PyTorch/Ultralytics and TensorRT FP16 can produce different
    confidence scores and boxes. In a stateful tracker, these
    differences can propagate and change later ROI calls.
-   The evaluated MAV-VID validation subset uses single-target
    sequences. Do not infer target-absent false-alarm performance from a
    subset in which all evaluated frames contain a target.
-   GT contact sheets are intended for human inspection.

## Data and model files

The `.gitignore` excludes local datasets, generated outputs, run
folders, model checkpoints (`.pt`, `.pth`), exported models (`.onnx`,
`.engine`), logs, and virtual environments. Do not commit raw/prepared
datasets, large checkpoints, machine-specific paths, credentials, or
environment files.

No dataset or pretrained checkpoint is redistributed by this repository.
Dataset access and redistribution must follow the original dataset
terms.

## Citation

Citation information will be added when the associated paper or preprint and its bibliographic details are publicly available.

## Software citation

Machine-readable citation metadata is provided in
[`CITATION.cff`](CITATION.cff). The archived software release
will also receive a permanent DOI through Zenodo.

## License

No open-source license is currently provided. Public availability
does not itself grant permission to reuse, modify, or redistribute
the code. Please contact the authors regarding permissions.

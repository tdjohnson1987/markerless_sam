# Markerless SAM — kinematics and kinetics

This is the working repo for comparing SAM 3D reconstruction against Vicon during lunges. SAM inference is done separately. Here, I use the saved outputs to check synchronization, compare joint angles and work towards kinetic estimates.

The main angle comparison now uses **matched geometric definitions on both systems**, calculated from the saved SAM keypoints and Vicon markers. The kinetics work is split into measured force-plate checks, exploratory total ground-reaction force (GRF) estimation and an OpenSim joint-moment workflow.

This is still a research pipeline. A notebook finishing without an error does not mean the synchronization, anatomical definitions or kinetic estimates have been validated.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Run the notebooks from the repository root or `notebooks/`. Check the subject, trial, cameras and input paths before running each one. They currently contain settings for different recordings, so changing one notebook does not configure the others.

OpenSim is only needed for `03_joint_kinetics.ipynb`. It is not installed by the pip requirements. Install it in the environment used by that notebook, using conda:

```bash
conda install -c opensim-org -c conda-forge opensim=4.6
```

Use a Jupyter kernel from that environment and check that `import opensim` works there.

## Local data

Keep the original recording exports in `lunge_sam_out/`. The main trial layout is:

```text
lunge_sam_out/
  S9/
    lunge_01/
      s9_lunge_0_1.c3d
      <camera-specific SAM raw NPZ and synchronization CSVs>
      <MediaPipe synchronization CSVs, where available>
results/
  S9/
    lunge_01/
      cam0/sync_candidate.json
      cam1/sync_candidate.json
      validation_matched_geometry/
      kinetics/
      kinetics_validation/registered_com_grf/
```

Some notebooks also recognise older flat export paths. Use the filename lookup in the notebook when arranging a recording; the different stages do not all expect the same export format.

The matched-angle workflow needs NPZ exports containing `keypoints3d`, `keypoint_names`, `frame_index` and original video-clock `time_ms`. Video synchronization signals use `ts` in milliseconds. Vicon uses its recording-relative clock, whose origin must match the one used for synchronization.

The GRF notebook reads body mass and height from `data/metadata/subjects.csv`, with columns `subject`, `mass_kg` and `height_m`. Use measured subject metadata.

## Notebook workflow

The notebook numbers are historical. For angle validation, run **01 → 02 as needed → 04**. For kinetics, start with **03_kinetics**, then use the total-GRF or OpenSim notebook for the relevant analysis.

### 01 — Synchronization

[`01_synchronisation.ipynb`](notebooks/01_synchronisation.ipynb) extracts the Vicon arm-elevation reference and compares it with the SAM and MediaPipe arm signals for each camera.

Each source writes its own `sync_candidate_sam.json/png` or `sync_candidate_mediapipe.json/png`. Inspect both, then set `SELECTED_SOURCE` explicitly for each camera. The selection cell writes the chosen result to `results/<subject>/<trial>/<camera>/sync_candidate.json`. Leaving the selection as `None` preserves an existing canonical candidate.

Selection still leaves `status='review'`. Check that both systems detected the same physical event, then check a second shared event where possible for clock drift. Do not choose a shift because it makes the joint-angle curves agree.

There is a separate S1 path for manually identified first-knee-bend timestamps. This needs its own event and timing review; it is not automatic arm-raise synchronization.

### 02 — Kinematics inspection

[`02_kinematics.ipynb`](notebooks/02_kinematics.ipynb) inspects the saved arrays and original-timebase SAM angle exports. It includes bilateral plots: left is red, right is green. Missing left-side measurements are reported rather than replaced with right-side values.

This notebook does not synchronize or calibrate the angles against Vicon. Check the configuration again in the bilateral plotting cell, which currently has its own subject settings.

### 04 — Matched geometric angle validation

[`04_validation.ipynb`](notebooks/04_validation.ipynb) is the current angle-validation notebook. It recomputes the SAM angles directly from the raw NPZ and compares both legs against Vicon angles calculated with the same mathematical definitions:

- Hip: unsigned sagittal trunk–thigh separation.
- Knee: sagittal knee flexion.
- Ankle: signed sagittal dorsiflexion proxy using the heel-to-toe axis.

SAM calculations use `src/joint_angle_geometry.py`. Vicon calculations use `src/vicon_parser.py`, with Harrington hip-joint-centre estimates and medial/lateral midpoint knee and ankle centres.

The notebook reuses the existing camera-specific shift once: `time_ms_aligned = time_ms + shift_ms`. It does not fit a new lag, subtract a bias or apply a 90° correction. Reference interpolation excludes unsupported ranges and substantial gaps.

Outputs go to `results/<subject>/<trial>/validation_matched_geometry/`. These include matched SAM angle CSVs, per-camera aligned trajectories, per-camera and combined `validation_metrics_matched_bilateral.csv`, plots and `validation_manifest.json`.

Metrics include RMSE, MAE, bias, correlation, range-of-motion error and peak errors. A global peak can select different repetitions in the two signals, so inspect peak-time errors before interpreting them.

**Matching the formulas does not make the landmarks anatomically identical.** These are geometric proxies, not native clinical 3D Cardan angles. Synchronization marked `review` means the comparison remains exploratory.

`04_validation_old.ipynb` retains the earlier CSV-based workflow and diagnostics. Use the current notebook for the matched-keypoint comparison.

"""Prepare EEGMI_Dataset_v1 from PhysioNet EEGMMIDB.

Example:
    python prepare_dataset.py --subjects 109 --out ./EEGMI_Dataset_v1

All frequency bands are independently filtered from each continuous Run,
then the same accepted T1/T2 events are epoched in every band.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import sklearn
from mne.datasets import eegbci
from sklearn.model_selection import GroupKFold

from dataset_config import (
    DATASET_NAME, DATASET_VERSION, SOURCE_DATASET, SOURCE_URL,
    RUNS, TARGET_SFREQ, EXPECTED_N_CHANNELS, EVENT_TO_LABEL, LABEL_NAMES,
    EPOCH_DURATION, N_SAMPLES, BANDS, FILTER_METHOD, FILTER_PHASE,
    FILTER_DESIGN, FILTER_LENGTH, FILTER_TRANSITION_BANDWIDTH, FILTER_WINDOW,
    FILTER_PAD, UNIT_SCALE, STORED_UNIT, STORAGE_DTYPE,
    ANNOTATION_DURATION_TOLERANCE_SAMPLES, N_SPLITS, BAND_FILE_TEMPLATE,
    METADATA_FILENAME, QC_FILENAME, SPLITS_FILENAME, MANIFEST_FILENAME,
)


def annotation_start_sample(raw, onset):
    """Use the same onset-to-sample convention as the team's original baseline."""
    return int(raw.time_as_index(
        [onset - raw.first_time], use_rounding=True
    )[0])


def prepare(subjects, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xs_by_band = {band: [] for band in BANDS}
    ys, groups, metadata_rows, qc_rows = [], [], [], []
    canonical_channels = None

    for subject in subjects:
        for run in RUNS:
            print(f"Loading S{subject:03d} R{run:02d} ...")
            # edf_path = eegbci.load_data(subject, [run])[0]
            # raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            # eegbci.standardize(raw)
            # 本地 EDF 数据目录
            edf_root = Path("/data/zhaoly/BIAI/mne_data/files/eegmmidb/1.0.0")
            # EDF 文件名
            filename = f"S{subject:03d}R{run:02d}.edf"
            # 兼容两种目录结构
            candidates = [
                edf_root / f"S{subject:03d}" / filename,
                edf_root / filename
            ]
            file_path = next(
                (p for p in candidates if p.exists()),
                None
            )
            if file_path is None:
                raise FileNotFoundError(
                    f"Missing EDF file: {filename}\n"
                    f"Search directory: {edf_root}"
                )
            print(f"Reading local file: {file_path}")
            raw = mne.io.read_raw_edf(str(file_path),preload=True,verbose=False)

            eegbci.standardize(raw)

            sfreq = float(raw.info["sfreq"])
            if not np.isclose(sfreq, TARGET_SFREQ):
                qc_rows.append({
                    "subject": subject, "run": run, "onset": np.nan,
                    "reason": f"unexpected sampling rate: {sfreq}",
                })
                continue

            if len(raw.ch_names) != EXPECTED_N_CHANNELS:
                qc_rows.append({
                    "subject": subject, "run": run, "onset": np.nan,
                    "reason": f"unexpected channel count: {len(raw.ch_names)}",
                })
                continue

            if canonical_channels is None:
                canonical_channels = list(raw.ch_names)
            if set(raw.ch_names) != set(canonical_channels):
                qc_rows.append({
                    "subject": subject, "run": run, "onset": np.nan,
                    "reason": "channel mismatch",
                })
                continue
            raw.reorder_channels(canonical_channels)

            # Build one shared list of accepted events for every frequency band.
            accepted_events = []
            min_duration = (
                EPOCH_DURATION
                - ANNOTATION_DURATION_TOLERANCE_SAMPLES / TARGET_SFREQ
            )
            for ann in raw.annotations:
                event = str(ann["description"])
                if event not in EVENT_TO_LABEL:
                    continue
                onset = float(ann["onset"])
                start = annotation_start_sample(raw, onset)
                reason = None
                if float(ann["duration"]) < min_duration:
                    reason = "short annotation"
                elif start < 0 or start + N_SAMPLES > raw.n_times:
                    reason = "boundary"

                if reason:
                    qc_rows.append({
                        "subject": subject, "run": run,
                        "onset": onset, "reason": reason,
                    })
                else:
                    accepted_events.append((onset, start, event))

            if not accepted_events:
                continue

            # Filter continuous data, not the short 4-second epochs.
            filtered_data = {}
            for band_name, (low, high) in BANDS.items():
                raw_band = raw.copy()
                raw_band.filter(
                    l_freq=low,
                    h_freq=high,
                    method=FILTER_METHOD,
                    phase=FILTER_PHASE,
                    fir_design=FILTER_DESIGN,
                    filter_length=FILTER_LENGTH,
                    l_trans_bandwidth=FILTER_TRANSITION_BANDWIDTH,
                    h_trans_bandwidth=FILTER_TRANSITION_BANDWIDTH,
                    fir_window=FILTER_WINDOW,
                    pad=FILTER_PAD,
                    verbose=False,
                )
                filtered_data[band_name] = raw_band.get_data()

            # The outer event loop guarantees exactly aligned sample order.
            for onset, start, event in accepted_events:
                label = EVENT_TO_LABEL[event]
                for band_name in BANDS:
                    epoch = filtered_data[band_name][:, start:start + N_SAMPLES]
                    xs_by_band[band_name].append(
                        (epoch * UNIT_SCALE).astype(STORAGE_DTYPE)
                    )

                sample_id = len(ys)
                ys.append(label)
                groups.append(subject)
                metadata_rows.append({
                    "sample_id": sample_id,
                    "subject": subject,
                    "run": run,
                    "onset": onset,
                    "event": event,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                })

    if not ys:
        raise RuntimeError("No valid epochs extracted; inspect QC and source files.")

    y = np.asarray(ys, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    sample_id = np.arange(len(y), dtype=np.int32)
    channels = np.asarray(canonical_channels, dtype="U")
    metadata = pd.DataFrame(metadata_rows)
    qc = pd.DataFrame(qc_rows, columns=["subject", "run", "onset", "reason"])

    if not np.array_equal(metadata["sample_id"].to_numpy(), sample_id):
        raise RuntimeError("Metadata sample order mismatch")

    for subject in np.unique(groups):
        if len(np.unique(y[groups == subject])) != 2:
            raise RuntimeError(f"Subject {subject} lacks one class; inspect QC")

    # Save one NPZ per band. The sample axis and all labels/groups are identical.
    for band_name in BANDS:
        X = np.stack(xs_by_band[band_name]).astype(np.float32)
        if len(X) != len(y):
            raise RuntimeError(f"Sample count mismatch for {band_name}")
        np.savez_compressed(
            out_dir / BAND_FILE_TEMPLATE.format(band=band_name),
            X=X,
            y=y,
            groups=groups,
            channels=channels,
            sample_id=sample_id,
            sfreq=np.asarray(TARGET_SFREQ),
            band=np.asarray(BANDS[band_name]),
            band_name=np.asarray(band_name),
            epoch_tmin=np.asarray(0.0),
            epoch_duration=np.asarray(EPOCH_DURATION),
            units=np.asarray(STORED_UNIT),
            label_names=np.asarray(LABEL_NAMES, dtype="U"),
        )
        print(f"Saved {band_name}: {X.shape}")

    metadata.to_csv(out_dir / METADATA_FILENAME, index=False)
    qc.to_csv(out_dir / QC_FILENAME, index=False)

    # Save fixed outer subject-independent GroupKFold indices.
    split_arrays = {}
    placeholder_X = np.zeros((len(y), 1), dtype=np.float32)
    splitter = GroupKFold(n_splits=N_SPLITS)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(placeholder_X, y, groups), start=1
    ):
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise RuntimeError(f"Subject leakage in fold {fold}")
        split_arrays[f"fold_{fold}_train"] = train_idx.astype(np.int32)
        split_arrays[f"fold_{fold}_test"] = test_idx.astype(np.int32)
    np.savez_compressed(out_dir / SPLITS_FILENAME, **split_arrays)

    manifest = {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "source_dataset": SOURCE_DATASET,
        "source_url": SOURCE_URL,
        "n_samples": int(len(y)),
        "n_subjects": int(len(np.unique(groups))),
        "subjects_present": [int(x) for x in np.unique(groups)],
        "label_counts": {
            LABEL_NAMES[0]: int(np.sum(y == 0)),
            LABEL_NAMES[1]: int(np.sum(y == 1)),
        },
        "X_shape_each_band": [int(len(y)), EXPECTED_N_CHANNELS, N_SAMPLES],
        "bands_hz": {k: list(v) for k, v in BANDS.items()},
        "sampling_rate_hz": TARGET_SFREQ,
        "epoch_tmin_seconds": 0.0,
        "epoch_duration_seconds": EPOCH_DURATION,
        "channels": canonical_channels,
        "stored_unit": STORED_UNIT,
        "stored_dtype": STORAGE_DTYPE,
        "subjects_requested": [int(x) for x in subjects],
        "runs": list(RUNS),
        "filter": {
            "method": FILTER_METHOD,
            "phase": FILTER_PHASE,
            "fir_design": FILTER_DESIGN,
            "filter_length": FILTER_LENGTH,
            "transition_bandwidth": FILTER_TRANSITION_BANDWIDTH,
            "window": FILTER_WINDOW,
            "padding": FILTER_PAD,
        },
        "qc": {
            "non_target_sfreq_runs_excluded": True,
            "non_64_channel_runs_excluded": True,
            "short_annotations_excluded": True,
            "boundary_epochs_excluded": True,
            "resampling": False,
            "ica": False,
            "artifact_rejection": False,
            "bad_channel_interpolation": False,
            "rereferencing": False,
            "baseline_correction": False,
        },
        "cross_validation": {
            "method": "GroupKFold",
            "n_splits": N_SPLITS,
            "group": "subject",
            "saved_file": "splits.npz",
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "mne": mne.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    with open(out_dir / MANIFEST_FILENAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n========== DATASET SUMMARY ==========")
    print("Samples:", len(y))
    print("Subjects:", len(np.unique(groups)))
    print("Labels [left, right]:", np.bincount(y))
    print("Channels:", len(channels))
    print("Bands:", list(BANDS))
    print("QC rows:", len(qc))
    print("Output:", out_dir.resolve())
    print("=====================================")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, default=109)
    parser.add_argument("--out", default="./EEGMI_Dataset_v1")
    args = parser.parse_args()
    if not 1 <= args.subjects <= 109:
        raise ValueError("--subjects must be between 1 and 109")
    mne.set_log_level("WARNING")
    prepare(range(1, args.subjects + 1), args.out)


if __name__ == "__main__":
    main()

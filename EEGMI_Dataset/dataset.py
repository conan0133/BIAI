"""Convenience loaders for EEGMI_Dataset_v1."""
from pathlib import Path
import numpy as np
import pandas as pd
from dataset_config import BANDS, BAND_FILE_TEMPLATE, METADATA_FILENAME, SPLITS_FILENAME


def load_band(data_dir, band="wide"):
    """Return X (N,64,640) float32 in uV, y (0=left,1=right), groups, channels."""
    if band not in BANDS:
        raise ValueError(f"Unknown band {band!r}; choose from {list(BANDS)}")
    path = Path(data_dir) / BAND_FILE_TEMPLATE.format(band=band)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        X, y, groups, channels = data["X"], data["y"], data["groups"], data["channels"]
    if X.ndim != 3 or X.shape[1:] != (64, 640):
        raise ValueError(f"Unexpected X shape: {X.shape}")
    if not (len(X) == len(y) == len(groups)):
        raise ValueError("X, y, groups have inconsistent sample counts")
    return X, y, groups, channels


def load_split(data_dir, fold=1):
    """Load fixed outer GroupKFold indices for fold 1..5."""
    if fold not in range(1, 6):
        raise ValueError("fold must be an integer from 1 to 5")
    with np.load(Path(data_dir) / SPLITS_FILENAME, allow_pickle=False) as data:
        train_idx = data[f"fold_{fold}_train"]
        test_idx = data[f"fold_{fold}_test"]
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError(f"Fold {fold}: train/test indices overlap")
    return train_idx, test_idx


def load_band_with_metadata(data_dir, band="wide"):
    X, y, groups, channels = load_band(data_dir, band)
    path = Path(data_dir) / BAND_FILE_TEMPLATE.format(band=band)
    with np.load(path, allow_pickle=False) as data:
        sample_id = data["sample_id"]
    metadata = pd.read_csv(Path(data_dir) / METADATA_FILENAME)
    if not np.array_equal(sample_id, metadata["sample_id"].to_numpy()):
        raise ValueError("Sample order mismatch between NPZ and metadata.csv")
    return X, y, groups, channels, sample_id, metadata


def validate_dataset(data_dir):
    """Check that all band files have identical sample IDs, labels, groups and channels."""
    reference = None
    for band in BANDS:
        path = Path(data_dir) / BAND_FILE_TEMPLATE.format(band=band)
        with np.load(path, allow_pickle=False) as data:
            current = {k: data[k] for k in ("sample_id", "y", "groups", "channels")}
            shape = data["X"].shape
        if reference is None:
            reference, reference_shape = current, shape
        else:
            for key in current:
                if not np.array_equal(reference[key], current[key]):
                    raise ValueError(f"Band alignment error in {band}: {key}")
            if shape != reference_shape:
                raise ValueError(f"X shape mismatch in {band}: {shape}")
    return {"aligned": True, "X_shape": reference_shape, "bands": list(BANDS)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--band", default="wide", choices=list(BANDS))
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    X, y, groups, channels = load_band(args.data_dir, args.band)
    tr, te = load_split(args.data_dir, args.fold)
    print("Band:", args.band, "X:", X.shape, X.dtype, "unit=uV")
    print("Labels:", np.bincount(y), "subjects:", len(np.unique(groups)))
    print("Channels:", len(channels), "fold:", args.fold, "train:", len(tr), "test:", len(te))
    print(validate_dataset(args.data_dir))

"""Authoritative preprocessing configuration for EEGMI Dataset v1.0."""

DATASET_NAME = "EEGMI_Dataset"
DATASET_VERSION = "1.0.0"
SOURCE_DATASET = "PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)"
SOURCE_URL = "https://physionet.org/content/eegmmidb/1.0.0/"

# S001-S109; only the selected left/right hand imagery runs are used.
SUBJECTS = tuple(range(1, 110))
RUNS = (4, 8, 12)

# Raw data acceptance criteria. Non-160 Hz runs are excluded, not resampled.
TARGET_SFREQ = 160.0
EXPECTED_N_CHANNELS = 64

# For the selected runs: T1 = left hand, T2 = right hand.
EVENT_TO_LABEL = {"T1": 0, "T2": 1}
LABEL_NAMES = ("left_hand", "right_hand")

# Extract 4 seconds starting at the event onset: 160 samples/second * 4 sec.
EPOCH_TMIN = 0.0
EPOCH_DURATION = 4.0
N_SAMPLES = int(TARGET_SFREQ * EPOCH_DURATION)  # 640

# Project-defined exploratory frequency bands (Hz).
# These are operational choices for this project, not universal boundaries.
BANDS = {
    "wide": (8.0, 30.0),
    "mu": (8.0, 13.0),
    "beta_low": (13.0, 20.0),
    "beta_high": (20.0, 30.0),
}

# MNE FIR zero-phase filtering; applied to each continuous Run BEFORE epoching.
FILTER_METHOD = "fir"
FILTER_PHASE = "zero"
FILTER_DESIGN = "firwin"
FILTER_LENGTH = "auto"
FILTER_TRANSITION_BANDWIDTH = "auto"
FILTER_WINDOW = "hamming"
FILTER_PAD = "reflect_limited"

# MNE returns Volts; saved X arrays are converted to microvolts.
RAW_UNIT = "V"
STORED_UNIT = "uV"
UNIT_SCALE = 1e6
STORAGE_DTYPE = "float32"

# QC: allow half a sample of duration-rounding tolerance.
ANNOTATION_DURATION_TOLERANCE_SAMPLES = 0.5
REQUIRE_EXACT_CHANNEL_SET = True
# This version does NOT perform resampling, ICA, artifact rejection,
# bad-channel interpolation, rereferencing, baseline correction or z-scoring.

# Fixed outer subject-independent evaluation split.
N_SPLITS = 5
SPLIT_METHOD = "sklearn.model_selection.GroupKFold"
SPLIT_GROUP = "subject_id"

BAND_FILE_TEMPLATE = "epochs_{band}.npz"
METADATA_FILENAME = "metadata.csv"
QC_FILENAME = "qc.csv"
SPLITS_FILENAME = "splits.npz"
MANIFEST_FILENAME = "manifest.json"

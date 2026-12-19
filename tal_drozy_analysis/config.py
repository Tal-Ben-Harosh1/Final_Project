"""Central configuration and constants for the DROZY analysis pipeline."""

from pathlib import Path

# Project paths (DROZY is strictly read-only)
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DROZY_DIR = REPO_ROOT / "DROZY"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUTS_DIR = REPO_ROOT / "outputs"

# Dataset structure (Massoz et al., 2016)
NUM_SUBJECTS = 14
NUM_SESSIONS_PER_SUBJECT = 3
KNOWN_MISSING_SESSIONS = {
    (7, 1),   # Did not happen (KSS recorded as 0)
    (9, 1),   # Lost in backup incident
    (10, 2),  # Lost in backup incident
    (12, 2),  # Lost in backup incident
    (12, 3),  # Lost in backup incident
    (13, 3),  # Lost in backup incident
}

# Sampling rates and durations
PVT_DURATION_S = 600.0
CAMERA_TARGET_FPS = 30.0
EXPECTED_INTERP_FRAMES = int(PVT_DURATION_S * CAMERA_TARGET_FPS)  # 18,000
PSG_SAMPLING_RATE_HZ = 512.0

# Standard PSG channels present in all 36 sessions (tests 1-1 and 2-1 also have 'Oz')
EEG_CHANNELS = ("Fz", "Cz", "C3", "C4", "Pz")
EOG_CHANNELS = ("EOG-V", "EOG-H")
AUX_CHANNELS = ("EMG", "ECG")
SYNC_CHANNELS = ("Cam-Sync", "PVT")
EXTRA_OPTIONAL_CHANNELS = ("Oz",)

# PVT thresholds (Massoz et al., 2016, Section 3.2 & 5.5)
PVT_FALSE_START_MS = 100.0
PVT_LAPSE_THRESHOLD_MS = 500.0
PVT_OVERRUN_MS = 30_000.0

# Ocular baseline & feature parameters (Massoz et al., 2016, Sections 5.3-5.6)
# 0-based indices into the 68-point facial landmark layout:
# Right eye (image left): corners (36, 39), upper (37, 38), lower (41, 40)
# Left eye (image right): corners (42, 45), upper (43, 44), lower (47, 46)
EYELID_PAIRS = (
    (37, 41),  # Right eye, left pair
    (38, 40),  # Right eye, right pair
    (43, 47),  # Left eye, left pair
    (44, 46),  # Left eye, right pair
)

BASELINE_ALPHA_0 = 0.4
BASELINE_ALPHA_D = 15.0
BASELINE_ALPHA_A = 0.5
BASELINE_ALPHA_B = 2.0
BASELINE_ALPHA_M = 0.7

PRE_STIMULUS_WINDOWS_S = (30, 35, 40, 45, 50, 55, 60)
POST_STIMULUS_TARGET_WINDOW_S = 60.0
MICROSLEEP_MIN_DURATION_S = 0.5

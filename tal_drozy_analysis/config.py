"""Constants and paths for the DROZY drowsiness project."""

from pathlib import Path

# Folders (DROZY is read-only; outputs are saved separately)
REPO_ROOT = Path(__file__).resolve().parent.parent
DROZY_DIR = REPO_ROOT / "DROZY"
OUTPUTS_DIR = REPO_ROOT / "outputs"

# Dataset setup (14 subjects, 3 PVT sessions each)
NUM_SUBJECTS = 14
NUM_SESSIONS = 3

# PSG channel names (512 Hz)
EEG_CHANNELS = ["Fz", "Cz", "C3", "C4", "Pz"]
EOG_CHANNELS = ["EOG-V", "EOG-H"]

# PVT thresholds from Massoz et al. (2016)
FALSE_START_MS = 100.0
LAPSE_THRESHOLD_MS = 500.0

# 4 vertical eyelid landmark pairs (0-based indices out of 68 facial landmarks)
# Right eye: (37, 41) & (38, 40) | Left eye: (43, 47) & (44, 46)
EYELID_PAIRS = [(37, 41), (38, 40), (43, 47), (44, 46)]

# Adaptive baseline parameters from Massoz et al. (2016), Eq. (2)
ALPHA_0 = 0.4
ALPHA_D = 15.0
ALPHA_A = 0.5
ALPHA_B = 2.0
ALPHA_M = 0.7

# Time windows (seconds) before and after each PVT stimulus
PRE_STIMULUS_WINDOWS_S = [30, 35, 40, 45, 50, 55, 60]
POST_STIMULUS_WINDOW_S = 60.0
MICROSLEEP_MIN_S = 0.5

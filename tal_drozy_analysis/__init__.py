"""DROZY drowsiness detection and multimodal EEG/EOG analysis package.

Organized into 6 role-based modules:
- ``config``: dataset paths and physiological/signal constants.
- ``data_and_eda``: read-only DROZY loaders and Stage 1 sync sanity checks.
- ``features``: ocular (105), MNE EEG/EOG (90), and compact camera (7) features.
- ``models``: leak-free LOSO CV for Stage 2 baseline, Stage 4 fusion, and Stage 5 training.
- ``app_fatigue_algorithm``: standalone camera-only inference module for the driving app.
- ``plots``: unified visualizations across all 5 stages.
"""

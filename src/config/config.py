"""
Configuration file for Audio Digit Classification project.
Contains all hyperparameters, paths, and settings.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Data paths
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
AUGMENTED_DATA_DIR = DATA_DIR / "augmented"

# Model paths
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
LOGS_DIR = MODELS_DIR / "logs"

# Results paths
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

# Audio processing parameters
AUDIO_CONFIG = {
    "sample_rate": 8000,
    "duration": 1.0,
    "n_mels": 128,
    "n_fft": 1024,
    "hop_length": 256,
    "fmin": 0,
    "fmax": 4000,
    "normalize": True
}

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    "pitch_shift": True,
    "time_stretch": True,
    "noise_factor": 0.05,
    "pitch_shift_steps": [-2, -1, 1, 2],
    "time_stretch_factors": [0.9, 1.1]
}

# Model architecture parameters
MODEL_CONFIG = {
    "input_channels": 1,
    "num_classes": 10,
    "dropout_rate": 0.3,
    "use_batch_norm": True
}

# Training parameters
TRAINING_CONFIG = {
    "batch_size": 32,
    "num_epochs": 50,
    "learning_rate": 0.001,
    "weight_decay": 1e-4,
    "test_size": 0.2,
    "random_state": 42,
    "early_stopping_patience": 10,
    "lr_scheduler_patience": 5,
    "lr_scheduler_factor": 0.5,
    "min_lr": 1e-6
}

# Dataset parameters
DATASET_CONFIG = {
    "dataset_name": "mteb/free-spoken-digit-dataset",
    "num_workers": 0,
    "pin_memory": True,
    "synthetic_fallback": True,
    "synthetic_samples": 3000
}

# Inference parameters
INFERENCE_CONFIG = {
    "confidence_threshold": 0.7,
    "top_k": 3,
    "live_audio_duration": 1.0,
    "live_sample_rate": 8000
}

# Logging parameters
LOGGING_CONFIG = {
    "log_level": "INFO",
    "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "save_logs": True
}

# Create directories if they don't exist
def create_directories():
    """Create all necessary directories for the project."""
    directories = [
        RAW_DATA_DIR, PROCESSED_DATA_DIR, AUGMENTED_DATA_DIR,
        CHECKPOINTS_DIR, LOGS_DIR, PLOTS_DIR, METRICS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")

if __name__ == "__main__":
    create_directories()

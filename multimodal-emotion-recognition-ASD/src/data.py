
"""Dataset utilities for the multimodal emotion-recognition experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


RAVDESS_CLASS_NAMES = [
    "Neutral", "Calm", "Happy", "Sad",
    "Angry", "Fearful", "Disgust", "Surprised"
]

SSBD_CLASS_NAMES = [
    "Positive excitement",
    "Negative distress",
    "Soothing self-regulation",
]


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _pick_array(archive, candidates: Sequence[str], required: bool = True):
    for key in candidates:
        if key in archive.files:
            return archive[key]
    if required:
        raise KeyError(
            f"None of the keys {list(candidates)} were found. "
            f"Available keys: {list(archive.files)}"
        )
    return None


def load_feature_archive(path: str | Path):
    """
    Load a feature NPZ archive.

    Expected arrays:
      X_video: [N, 40, 1280]
      X_audio: [N, 40, 25]
      y or Y: integer labels or one-hot labels.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature archive not found: {path}\n"
            "Set the correct path in the notebook configuration cell."
        )

    archive = np.load(path, allow_pickle=True)
    x_video = np.asarray(
        _pick_array(archive, ("X_video", "Xv", "video_features")),
        dtype=np.float32,
    )
    x_audio = np.asarray(
        _pick_array(archive, ("X_audio", "Xa", "audio_features")),
        dtype=np.float32,
    )
    labels = np.asarray(
        _pick_array(archive, ("y", "labels", "Y"))
    )

    if labels.ndim == 2:
        if labels.shape[1] < 2:
            raise ValueError(f"Unexpected one-hot label shape: {labels.shape}")
        if not np.allclose(labels.sum(axis=1), 1):
            raise ValueError("2D labels are not one-hot encoded.")
        labels = labels.argmax(axis=1)

    labels = labels.astype(np.int64)

    validate_feature_arrays(x_video, x_audio, labels)
    return x_video, x_audio, labels


def validate_feature_arrays(
    x_video: np.ndarray,
    x_audio: np.ndarray,
    labels: np.ndarray,
    expected_video_dim: int = 1280,
    expected_audio_dim: int = 25,
    expected_seq_len: int = 40,
) -> None:
    """Raise an informative error if feature arrays are inconsistent."""
    if x_video.ndim != 3 or x_audio.ndim != 3:
        raise ValueError("Video and audio features must be 3-D arrays [N,T,D].")
    if x_video.shape[0] != x_audio.shape[0] or x_video.shape[0] != len(labels):
        raise ValueError("Sample counts differ between video, audio and labels.")
    if x_video.shape[1] != expected_seq_len or x_audio.shape[1] != expected_seq_len:
        raise ValueError(f"Each modality must contain {expected_seq_len} time steps.")
    if x_video.shape[2] != expected_video_dim:
        raise ValueError(f"Expected {expected_video_dim} video features.")
    if x_audio.shape[2] != expected_audio_dim:
        raise ValueError(f"Expected {expected_audio_dim} audio features.")
    for name, array in (("video", x_video), ("audio", x_audio)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} features contain NaN or infinite values.")


class FeatureDataset(Dataset):
    """Paired video/audio feature dataset with optional light augmentation."""

    def __init__(
        self,
        x_video: np.ndarray,
        x_audio: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.05,
        scale_range: tuple[float, float] = (0.9, 1.1),
    ):
        validate_feature_arrays(x_video, x_audio, labels)
        self.x_video = torch.as_tensor(x_video, dtype=torch.float32)
        self.x_audio = torch.as_tensor(x_audio, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.augment = augment
        self.noise_std = noise_std
        self.scale_range = scale_range

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        video = self.x_video[index].clone()
        audio = self.x_audio[index].clone()
        label = self.labels[index]

        if self.augment:
            low, high = self.scale_range
            scale = torch.empty(1).uniform_(low, high).item()
            video = video * scale + self.noise_std * torch.randn_like(video)
            audio = audio * scale + self.noise_std * torch.randn_like(audio)

        return video, audio, label


def ravdess_three_way_split(labels: np.ndarray, seed: int = 42):
    """
    Reproduce the Kaggle comparison split:
    70% train, 10% validation, 20% test (stratified).
    """
    indices = np.arange(len(labels))
    train_val, test = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        train_val,
        test_size=0.125,
        random_state=seed,
        stratify=labels[train_val],
    )
    return train, val, test


def ssbd_random_split(labels: np.ndarray, seed: int = 42):
    """
    Reproduce the Colab random stratified split:
    approximately 70% train, 15% validation, 15% test.
    This split is not group-aware.
    """
    indices = np.arange(len(labels))
    train, temporary = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=labels
    )
    val, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=seed,
        stratify=labels[temporary],
    )
    return train, val, test

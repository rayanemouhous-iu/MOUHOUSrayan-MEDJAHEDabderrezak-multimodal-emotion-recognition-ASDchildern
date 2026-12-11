
"""Video/audio feature extraction utilities adapted from the Kaggle notebook."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import opensmile


SEQ_LEN = 40
VIDEO_DIM = 1280
AUDIO_DIM = 25
AUDIO_SR = 16000


def create_video_extractor(device=None):
    """Return the ImageNet-pretrained EfficientNet-B0 feature extractor and transform."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = nn.Identity()
    model = model.to(device).eval()
    return model, weights.transforms(), device


@torch.no_grad()
def extract_video_features(video_path, model, transform, device, seq_len=SEQ_LEN):
    """Uniformly sample 40 frames and extract 1280-D EfficientNet-B0 features."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frame count: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, seq_len).astype(int)
    wanted = set(frame_indices.tolist())
    frames = []
    current_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if current_idx in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        current_idx += 1
        if current_idx > frame_indices[-1]:
            break
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    if len(frames) != seq_len:
        indices = np.linspace(0, len(frames) - 1, seq_len).astype(int)
        frames = [frames[i] for i in indices]

    batch = torch.stack([transform(frame) for frame in frames]).to(device)
    features = []
    for start in range(0, len(batch), 16):
        x = model.features(batch[start:start + 16])
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        features.append(x.cpu().numpy())

    result = np.concatenate(features, axis=0).astype(np.float32)
    if result.shape != (seq_len, VIDEO_DIM):
        raise RuntimeError(f"Unexpected video feature shape: {result.shape}")
    return result


def create_audio_extractor():
    """Create OpenSMILE eGeMAPSv02 low-level descriptor extractor."""
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )


def extract_audio_features(
    video_path,
    smile,
    cache_dir,
    seq_len=SEQ_LEN,
    sample_rate=AUDIO_SR,
):
    """Extract mono 16-kHz audio with FFmpeg and resample eGeMAPS to 40 x 25."""
    video_path = Path(video_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{video_path.stem}_audio.wav"

    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path), "-vn", "-ac", "1",
        "-ar", str(sample_rate), "-f", "wav", str(wav_path),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for {video_path}:\n{completed.stderr}")

    try:
        frame = smile.process_file(str(wav_path))
        features = frame.values.astype(np.float32)
    finally:
        wav_path.unlink(missing_ok=True)

    if features.ndim != 2 or features.shape[1] != AUDIO_DIM:
        raise RuntimeError(f"Expected eGeMAPS with 25 columns; got {features.shape}")
    if features.shape[0] == 0:
        raise RuntimeError(f"Empty audio features for: {video_path}")

    selected = np.linspace(0, features.shape[0] - 1, seq_len).astype(int)
    result = features[selected].astype(np.float32)
    if result.shape != (seq_len, AUDIO_DIM):
        raise RuntimeError(f"Unexpected audio feature shape: {result.shape}")
    return result


def apply_ravdess_scalers(x_video, x_audio, scaler_path):
    """
    Apply the fitted RAVDESS scalers to another dataset (e.g. SSBD).

    The scaler pickle must contain {'sv': StandardScaler(), 'sa': StandardScaler()}.
    Do not fit fresh scalers on the target dataset for the RAVDESS -> SSBD transfer run.
    """
    import pickle

    with open(scaler_path, "rb") as file:
        scalers = pickle.load(file)

    video_scaler = scalers["sv"]
    audio_scaler = scalers["sa"]

    n, t, dv = x_video.shape
    _, _, da = x_audio.shape

    video_scaled = video_scaler.transform(
        x_video.reshape(-1, dv)
    ).reshape(n, t, dv).astype(np.float32)

    audio_scaled = audio_scaler.transform(
        x_audio.reshape(-1, da)
    ).reshape(n, t, da).astype(np.float32)

    return video_scaled, audio_scaled


def extract_video_audio_dataset(records, model, transform, device, smile, cache_dir):
    """
    Extract paired features from records with 'path' and 'label' fields.

    Returns raw arrays:
      X_video: [N, 40, 1280]
      X_audio: [N, 40, 25]
      y:       [N]
    Failed records are skipped and reported; inspect the returned manifest.
    """
    video_features, audio_features, labels, manifest = [], [], [], []

    for row in records:
        path = Path(row["path"])
        label = int(row["label"])
        try:
            video = extract_video_features(path, model, transform, device)
            audio = extract_audio_features(path, smile, cache_dir)
            video_features.append(video)
            audio_features.append(audio)
            labels.append(label)
            manifest.append({"path": str(path), "label": label, "status": "ok"})
        except Exception as exc:
            manifest.append({
                "path": str(path), "label": label,
                "status": "failed", "error": repr(exc)
            })

    if not video_features:
        raise RuntimeError("No usable video/audio samples were extracted.")

    return (
        np.stack(video_features).astype(np.float32),
        np.stack(audio_features).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        manifest,
    )

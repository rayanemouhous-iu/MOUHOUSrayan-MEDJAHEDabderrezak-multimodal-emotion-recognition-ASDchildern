
"""Multimodal temporal architectures used in the supplied Colab/Kaggle notebooks."""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except ImportError:  # Allows the Transformer/BiLSTM parts to be imported without Mamba.
    Mamba = None


def _require_mamba():
    if Mamba is None:
        raise ImportError(
            "The Mamba models require mamba-ssm and its CUDA-compatible dependencies."
        )


class MambaCheckpointBackbone(nn.Module):
    """
    Checkpoint-compatible final Mamba backbone used for RAVDESS -> SSBD transfer.

    Input:
        video [B, 40, 1280]
        audio [B, 40, 25]
    Output:
        fused feature [B, 384]
    """
    def __init__(
        self,
        video_dim: int = 1280,
        audio_dim: int = 25,
        d_model: int = 192,
        d_state: int = 32,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        _require_mamba()

        self.proj_v = nn.Sequential(
            nn.Linear(video_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.proj_a = nn.Sequential(
            nn.Linear(audio_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.mamba_v = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.mamba_a = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.norm_v = nn.LayerNorm(d_model)
        self.norm_a = nn.LayerNorm(d_model)

        fusion_dim = 2 * d_model
        self.mamba_fus = Mamba(
            d_model=fusion_dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.norm_fus = nn.LayerNorm(fusion_dim)

    def forward(self, x_video, x_audio):
        if x_video.ndim != 3 or x_audio.ndim != 3:
            raise ValueError("Inputs must have shape [batch, time, features].")
        if x_video.shape[1] != x_audio.shape[1]:
            raise ValueError("Video and audio sequences must have the same length.")

        video = self.norm_v(self.mamba_v(self.proj_v(x_video)))
        audio = self.norm_a(self.mamba_a(self.proj_a(x_audio)))
        fused = torch.cat((video, audio), dim=-1)
        fused = self.norm_fus(self.mamba_fus(fused))
        return fused.mean(dim=1)


class MambaCheckpointClassifier(nn.Module):
    """Classifier head compatible with the supplied RAVDESS Mamba checkpoint."""
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.backbone = MambaCheckpointBackbone()
        self.classifier = nn.Sequential(
            nn.Identity(),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_video, x_audio):
        return self.classifier(self.backbone(x_video, x_audio))


class DualCrossAttention(nn.Module):
    """Bidirectional audio/video cross-attention fusion used in the comparison run."""
    def __init__(self, d_model: int, n_heads: int = 8):
        super().__init__()
        self.audio_to_video = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True
        )
        self.video_to_audio = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True
        )
        self.norm_av = nn.LayerNorm(d_model)
        self.norm_va = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(d_model),
        )

    def forward(self, video, audio):
        audio_context, _ = self.audio_to_video(
            query=audio, key=video, value=video
        )
        audio_context = self.norm_av(audio_context + audio)

        video_context, _ = self.video_to_audio(
            query=video, key=audio, value=audio
        )
        video_context = self.norm_va(video_context + video)

        return self.proj(torch.cat((audio_context, video_context), dim=-1))


class MambaTemporal(nn.Module):
    def __init__(self, d_model: int, d_state: int = 32, d_conv: int = 4, expand: int = 2):
        super().__init__()
        _require_mamba()
        self.mamba = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.mamba(x) + x)


class TransformerTemporal(nn.Module):
    def __init__(self, d_model: int, seq_len: int, nhead: int = 8, num_layers: int = 2):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.2,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h = x + self.pos[:, :x.size(1), :]
        h = self.encoder(h)
        return self.norm(h + x)


class LSTMTemporal(nn.Module):
    def __init__(self, d_model: int, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.norm(h + x)


class DCAComparisonBackbone(nn.Module):
    """
    Common backbone for the Kaggle Mamba/Transformer/LSTM comparison.

    Important: this is a separate DCA-fusion experiment. It is not the same
    architecture as MambaCheckpointBackbone, which uses concatenation followed
    by a dedicated Mamba fusion block.
    """
    def __init__(
        self,
        temporal_type: str,
        d_video: int = 1280,
        d_audio: int = 25,
        d_model: int = 192,
        seq_len: int = 40,
        d_state: int = 32,
    ):
        super().__init__()
        self.proj_v = nn.Sequential(
            nn.Linear(d_video, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.proj_a = nn.Sequential(
            nn.Linear(d_audio, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        kind = temporal_type.lower()
        if kind == "mamba":
            self.temporal_v = MambaTemporal(d_model, d_state=d_state)
            self.temporal_a = MambaTemporal(d_model, d_state=d_state)
        elif kind == "transformer":
            self.temporal_v = TransformerTemporal(d_model, seq_len, nhead=8, num_layers=2)
            self.temporal_a = TransformerTemporal(d_model, seq_len, nhead=8, num_layers=2)
        elif kind in {"lstm", "bilstm"}:
            self.temporal_v = LSTMTemporal(d_model, num_layers=2)
            self.temporal_a = LSTMTemporal(d_model, num_layers=2)
        else:
            raise ValueError(f"Unknown temporal_type: {temporal_type}")

        self.fusion = DualCrossAttention(
            d_model=d_model, n_heads=8 if d_model % 8 == 0 else 4
        )
        self.output_dim = d_model

    def forward(self, x_video, x_audio):
        video = self.temporal_v(self.proj_v(x_video))
        audio = self.temporal_a(self.proj_a(x_audio))
        fused = self.fusion(video, audio)
        return fused.mean(dim=1)


class DCAComparisonClassifier(nn.Module):
    def __init__(self, temporal_type: str, num_classes: int = 8, d_model: int = 192, seq_len: int = 40):
        super().__init__()
        self.backbone = DCAComparisonBackbone(
            temporal_type=temporal_type, d_model=d_model, seq_len=seq_len
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.backbone.output_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_video, x_audio):
        return self.classifier(self.backbone(x_video, x_audio))


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        return x + self.pos_embedding[:, :x.size(1), :]


class TransformerBranch(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout, seq_len):
        super().__init__()
        self.pos = LearnedPositionalEncoding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.encoder(self.pos(x)))


class MultimodalTransformer(nn.Module):
    """Separate video/audio Transformer branches followed by Transformer fusion."""
    def __init__(
        self,
        video_dim=1280,
        audio_dim=25,
        d_model=128,
        nhead=4,
        num_layers=1,
        dim_feedforward=256,
        dropout=0.30,
        seq_len=40,
        num_classes=8,
    ):
        super().__init__()
        self.proj_v = nn.Sequential(nn.Linear(video_dim, d_model), nn.LayerNorm(d_model))
        self.proj_a = nn.Sequential(nn.Linear(audio_dim, d_model), nn.LayerNorm(d_model))

        self.transformer_v = TransformerBranch(
            d_model, nhead, num_layers, dim_feedforward, dropout, seq_len
        )
        self.transformer_a = TransformerBranch(
            d_model, nhead, num_layers, dim_feedforward, dropout, seq_len
        )

        fusion_dim = 2 * d_model
        self.fusion_pos = LearnedPositionalEncoding(seq_len, fusion_dim)
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=nhead,
            dim_feedforward=2 * dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_fusion = nn.TransformerEncoder(
            fusion_layer, num_layers=num_layers
        )
        self.norm_fusion = nn.LayerNorm(fusion_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_video, x_audio):
        video = self.transformer_v(self.proj_v(x_video))
        audio = self.transformer_a(self.proj_a(x_audio))
        fused = torch.cat((video, audio), dim=-1)
        fused = self.norm_fusion(self.transformer_fusion(self.fusion_pos(fused)))
        pooled = fused.mean(dim=1)
        return self.classifier(pooled)


class BiLSTMMultimodal(nn.Module):
    """Colab BiLSTM model: BiLSTM per modality, concatenation, fusion BiLSTM."""
    def __init__(
        self,
        num_classes: int = 8,
        hidden_branch: int = 64,
        hidden_fusion: int = 128,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.video_proj = nn.Sequential(nn.Linear(1280, 128), nn.LayerNorm(128))
        self.audio_proj = nn.Sequential(nn.Linear(25, 128), nn.LayerNorm(128))
        self.video_lstm = nn.LSTM(
            128, hidden_branch, num_layers=1, batch_first=True, bidirectional=True
        )
        self.audio_lstm = nn.LSTM(
            128, hidden_branch, num_layers=1, batch_first=True, bidirectional=True
        )
        self.fusion_lstm = nn.LSTM(
            256, hidden_fusion, num_layers=1, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_video, x_audio):
        video, _ = self.video_lstm(self.video_proj(x_video))
        audio, _ = self.audio_lstm(self.audio_proj(x_audio))
        fused = torch.cat((video, audio), dim=-1)
        fused, _ = self.fusion_lstm(fused)
        pooled = self.dropout(fused.mean(dim=1))
        return self.classifier(pooled)

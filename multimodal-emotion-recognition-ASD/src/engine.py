
"""Training and evaluation helpers. Model selection uses validation only."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    true, pred = [], []

    for x_video, x_audio, labels in loader:
        x_video = x_video.to(device)
        x_audio = x_audio.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_video, x_audio)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        true.extend(labels.detach().cpu().numpy())
        pred.extend(logits.argmax(dim=1).detach().cpu().numpy())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(true, pred),
        "precision_macro": precision_score(true, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(true, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(true, pred, average="macro", zero_division=0),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    true, pred, probabilities = [], [], []

    for x_video, x_audio, labels in loader:
        x_video = x_video.to(device)
        x_audio = x_audio.to(device)
        labels_device = labels.to(device)
        logits = model(x_video, x_audio)
        loss = criterion(logits, labels_device)
        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * labels.size(0)
        true.extend(labels.cpu().numpy())
        pred.extend(logits.argmax(dim=1).cpu().numpy())
        probabilities.append(probs.cpu().numpy())

    y_true = np.asarray(true)
    y_pred = np.asarray(pred)
    y_prob = np.concatenate(probabilities, axis=0)

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def fit_with_early_stopping(
    model,
    train_loader,
    validation_loader,
    optimizer,
    criterion,
    device,
    epochs=40,
    patience=8,
    scheduler=None,
    grad_clip=1.0,
):
    """
    Train using validation macro-F1 for checkpoint selection.
    The test set must be evaluated only once after training.
    """
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = {
        "train_loss": [], "train_f1": [],
        "val_loss": [], "val_accuracy": [], "val_f1": [],
    }
    started = time.time()

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, grad_clip
        )
        val_metrics = evaluate(model, validation_loader, criterion, device)

        history["train_loss"].append(train_metrics["loss"])
        history["train_f1"].append(train_metrics["f1_macro"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_macro"])

        if scheduler is not None:
            scheduler.step()

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_f1={val_metrics['f1_macro']:.4f}"
        )

        if stale_epochs >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")

    model.load_state_dict(best_state)
    elapsed_minutes = (time.time() - started) / 60.0

    return model, history, {
        "best_val_f1": best_f1,
        "best_epoch": best_epoch,
        "elapsed_minutes": elapsed_minutes,
    }

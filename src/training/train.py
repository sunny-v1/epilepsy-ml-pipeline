"""Training, cross-validation, hyperparameter tuning, and splitting utilities."""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split

from src.models.deep import get_device

logger = logging.getLogger(__name__)


def _to_tensor(data: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Convert an array-like object or tensor to a tensor on `device`."""
    if isinstance(data, torch.Tensor):
        return data.to(device=device, dtype=dtype)
    return torch.tensor(np.asarray(data), dtype=dtype, device=device)


def _predict_logits(model: nn.Module, X: Any, device: torch.device | None = None) -> torch.Tensor:
    """Run forward inference on `model` in evaluation mode without gradient tracking."""
    resolved_device = device or get_device()
    model = model.to(resolved_device)
    model.eval()
    with torch.no_grad():
        return model(_to_tensor(X, torch.float32, resolved_device))


def hyperparameter_tuning(
    model: BaseEstimator,
    param_grid: dict[str, Any] | list[dict[str, Any]],
    X_train: Any,
    y_train: Any,
    cv: int = 5,
    scoring: str = "f1_weighted",
    n_jobs: int = -1,
) -> tuple[BaseEstimator, dict[str, Any], dict[str, Any]]:
    """Run stratified grid search and return `(best_estimator, best_params, cv_results)`."""
    grid_search = GridSearchCV(model, param_grid, cv=cv, n_jobs=n_jobs, scoring=scoring)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.cv_results_


def cross_val_evaluate(
    model: BaseEstimator,
    X_train: Any,
    y_train: Any,
    cv: int = 5,
    random_state: int = 42,
    return_train_score: bool = True,
) -> dict[str, np.ndarray]:
    """Run stratified k-fold cross-validation across standard classification metrics."""
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring: dict[str, str] = {
        "accuracy": "accuracy",
        "f1_weighted": "f1_weighted",
        "f1_macro": "f1_macro",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
    }
    if len(np.unique(y_train)) == 2:
        scoring["roc_auc"] = "roc_auc"
    return cross_validate(
        model, X_train, y_train, cv=splitter, scoring=scoring, return_train_score=return_train_score
    )


def train_torch(
    model: nn.Module,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: torch.device | None = None,
    early_stopping: bool = True,
    patience: int = 5,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """
    Train a PyTorch classifier with optional early stopping, restoring the best
    validation-loss checkpoint upon completion.
    """
    resolved_device = device or get_device()
    model = model.to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train_t = _to_tensor(X_train, torch.float32, resolved_device)
    y_train_t = _to_tensor(y_train, torch.long, resolved_device)
    X_val_t = _to_tensor(X_val, torch.float32, resolved_device)
    y_val_t = _to_tensor(y_val, torch.long, resolved_device)

    train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    n_train = len(train_dataset)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "train_acc": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * X_batch.size(0)
            epoch_correct += (logits.argmax(dim=1) == y_batch).sum().item()

        train_loss = epoch_loss / n_train
        train_acc = epoch_correct / n_train
        val_loss, val_acc = evaluate_torch(model, X_val_t, y_val_t, resolved_device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose and epoch % max(1, epochs // 10) == 0:
            logger.info(
                "Epoch %d/%d - Train Loss: %.4f, Train Acc: %.4f | Val Loss: %.4f, Val Acc: %.4f",
                epoch,
                epochs,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        elif early_stopping:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    model.load_state_dict(best_state)
    return model, history


def evaluate_torch(
    model: nn.Module,
    X: Any,
    y: Any,
    device: torch.device | None = None,
) -> tuple[float, float]:
    """Evaluate a PyTorch classifier and return `(loss, accuracy)`."""
    resolved_device = device or get_device()
    logits = _predict_logits(model, X, resolved_device)
    y_t = _to_tensor(y, torch.long, resolved_device)
    loss = F.cross_entropy(logits, y_t).item()
    accuracy = (logits.argmax(dim=1) == y_t).float().mean().item()
    return loss, accuracy


def predict_torch(
    model: nn.Module,
    X: Any,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(predicted_labels, class_probabilities)` as NumPy arrays."""
    logits = _predict_logits(model, X, device)
    proba = torch.softmax(logits, dim=1)
    pred = logits.argmax(dim=1)
    return pred.cpu().numpy(), proba.cpu().numpy()


def split_data(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split a DataFrame into stratified `(X_train, X_val, X_test, y_train, y_val, y_test)`."""
    if not 0 < test_size < 1 or not 0 < val_size < 1 or (test_size + val_size) >= 1:
        raise ValueError("`test_size` and `val_size` must be in (0, 1) and sum to < 1.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size / (1.0 - test_size),
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

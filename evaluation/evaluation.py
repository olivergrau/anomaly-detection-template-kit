from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

def evaluate_model(
        model: nn.Module,
        dataloader: DataLoader,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[List[float], List[int]]:
    """
    Evaluates a trained autoencoder on a test set with ground-truth masks.
    Returns patch-wise reconstruction errors and ground-truth binary labels.

    Args:
        model (nn.Module): Trained autoencoder model
        dataloader (DataLoader): DataLoader from AnomalyPatchDataset (test mode)
        device (str): Device to run evaluation on

    Returns:
        Tuple[List[float], List[int]]: List of reconstruction errors and ground-truth labels
    """
    model.eval()
    model.to(device)

    errors = []
    labels = []

    with torch.no_grad():
        for images, masks, patch_labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            outputs, _, _ = model(images)

            batch_errors = torch.mean((outputs - images) ** 2, dim=[1, 2, 3])  # per-sample error
            errors.extend(batch_errors.cpu().numpy())
            labels.extend(patch_labels.cpu().numpy())
    
    model.train()    
    
    return errors, labels

def evaluate_scores(errors: List[float], labels: List[int], threshold: float = None):
    """
    Computes and prints ROC AUC, precision, recall, F1 score, and optionally plots the ROC curve.
    If no threshold is provided, one is chosen based on the 95th percentile of normal errors.

    Args:
        errors (List[float]): Reconstruction errors per patch
        labels (List[int]): Ground truth binary labels (0 = normal, 1 = defective)
        threshold (float, optional): Decision threshold. If None, determined automatically.
    """
    errors = np.array(errors)
    labels = np.array(labels)

    # ROC AUC
    roc_auc = roc_auc_score(labels, errors)
    print(f"ROC AUC Score: {roc_auc:.4f}")

    # Determine threshold if not given (95th percentile of normal errors)
    if threshold is None:
        threshold = np.percentile(errors[labels == 0], 95)
        print(f"Auto-selected threshold (95th percentile of normal errors): {threshold:.4f}")
    else:
        print(f"Using provided threshold: {threshold:.4f}")

    # Predict anomalies using threshold
    preds = (errors > threshold).astype(int)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(labels, errors)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

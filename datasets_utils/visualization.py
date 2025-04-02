import torchvision.utils as vutils

import matplotlib.pyplot as plt
import torch
import numpy as np

def visualize_error_overlay(
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        n: int = 4,
        alpha: float = 0.5
):
    """
    Visualizes original images with overlaid error heatmaps.

    Args:
        inputs (Tensor): Original images, shape (B, 1, H, W)
        reconstructions (Tensor): Reconstructed images, shape (B, 1, H, W)
        n (int): Number of examples to show
        alpha (float): Transparency of the heatmap overlay
    """
    inputs = inputs[:n].cpu()
    reconstructions = reconstructions[:n].cpu()
    errors = torch.abs(inputs - reconstructions)

    fig, axs = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axs = [axs]

    for i in range(n):
        base_img = inputs[i].squeeze().numpy()
        heatmap = errors[i].squeeze().numpy()

        axs[i].imshow(base_img, cmap='gray')
        axs[i].imshow(heatmap, cmap='hot', alpha=alpha)
        axs[i].set_title(f"Overlay {i+1}")
        axs[i].axis('off')

    plt.tight_layout()
    plt.show()

def visualize_reconstruction_errors(
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        n: int = 4
):
    """
    Visualizes original images, reconstructions, and error heatmaps side by side.

    Args:
        inputs (Tensor): Original images, shape (B, 1, H, W)
        reconstructions (Tensor): Reconstructed images, shape (B, 1, H, W)
        n (int): Number of examples to show
    """
    inputs = inputs[:n].cpu()
    reconstructions = reconstructions[:n].cpu()
    errors = torch.abs(inputs - reconstructions)

    fig, axs = plt.subplots(n, 3, figsize=(10, 3 * n))

    for i in range(n):
        axs[i, 0].imshow(inputs[i].squeeze(), cmap='gray')
        axs[i, 0].set_title("Original")
        axs[i, 1].imshow(reconstructions[i].squeeze(), cmap='gray')
        axs[i, 1].set_title("Reconstruction")
        axs[i, 2].imshow(errors[i].squeeze(), cmap='hot')
        axs[i, 2].set_title("Error Heatmap")

        for ax in axs[i]:
            ax.axis('off')

    plt.tight_layout()
    plt.show()

def show_test_batch(images, masks, labels, n=4, grayscale=True):
    """
    Visualize a batch of test images with their masks and binary labels.
    
    Args:
        images (Tensor): Batch of images (B, 1, H, W)
        masks (Tensor): Batch of masks (B, 1, H, W)
        labels (Tensor): Binary labels (B,)
        n (int): Number of examples to show
    """
    images = images[:n]
    masks = masks[:n]
    labels = labels[:n]

    fig, axs = plt.subplots(n, 2, figsize=(6, 3 * n))
    for i in range(n):
        if grayscale:
            axs[i, 0].imshow(images[i].squeeze().numpy(), cmap='gray')
            axs[i, 0].set_title(f"Image Patch [{labels[i].item()}]")
            axs[i, 1].imshow(masks[i].squeeze().numpy(), cmap='gray')
            axs[i, 1].set_title("Ground Truth Mask")
            for ax in axs[i]:
                ax.axis('off')
        else:
            img = images[i][0].cpu().numpy()  # take channel 0 (all 3 are the same if repeated)
            mask = masks[i][0].cpu().numpy()
    
            axs[i, 0].imshow(img, cmap='gray')
            axs[i, 0].set_title(f"Image Patch [{labels[i].item()}]")
            axs[i, 1].imshow(mask, cmap='gray')
            axs[i, 1].set_title("Ground Truth Mask")

        for ax in axs[i]:
            ax.axis('off')
    plt.tight_layout()
    plt.show()


def show_train_batch(images, n=6):
    """
    Visualize a batch of training images.

    Args:
        images (Tensor): Batch of images (B, 1, H, W)
        n (int): Number of examples to show
    """
    images = images[:n]
    grid = vutils.make_grid(images, nrow=n, padding=2, normalize=True)
    npimg = grid.numpy()
    plt.figure(figsize=(n * 2, 2))
    plt.imshow(np.transpose(npimg, (1, 2, 0)), cmap='gray')
    plt.title("Training Patches")
    plt.axis('off')
    plt.show()
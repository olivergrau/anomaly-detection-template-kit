import matplotlib.pyplot as plt
import numpy as np
import torchvision.utils as vutils


def show_test_batch(images, masks, labels, n=4):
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
        axs[i, 0].imshow(images[i].squeeze().numpy(), cmap='gray')
        axs[i, 0].set_title(f"Image Patch [{labels[i].item()}]")
        axs[i, 1].imshow(masks[i].squeeze().numpy(), cmap='gray')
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
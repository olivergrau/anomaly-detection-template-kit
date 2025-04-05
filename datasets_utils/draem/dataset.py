import os
import random
import torch
import numpy as np
from PIL import Image
from typing import Callable, Optional, Tuple
from torch.utils.data import Dataset
import torchvision.transforms as T

def random_blob_corruption(img_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Example corruption transform that randomly places a 'blob' on the image.

    Args:
        img_tensor (Tensor): The original patch of shape [C, H, W], range [0,1].

    Returns:
        corrupted_img (Tensor): The corrupted patch (same shape).
        anomaly_mask (Tensor): A binary mask [1, H, W], where 1 = synthetic anomaly.
    """
    # clone the original
    corrupted_img = img_tensor.clone()
    C, H, W = corrupted_img.shape

    # create a mask of zeros
    anomaly_mask = torch.zeros((1, H, W), dtype=torch.float32)

    # let's do a simple random 'circle' as an anomaly
    center_x = random.randint(0, W - 1)
    center_y = random.randint(0, H - 1)
    radius = random.randint(5, min(H, W) // 4)

    # random color for the blob
    # let's pick a random grayscale in [0,1] if single channel, or random per channel
    if C == 1:
        blob_color = random.uniform(0.0, 1.0)
    else:
        blob_color = [random.uniform(0.0, 1.0) for _ in range(C)]

    # fill circle in mask + corrupted_img
    for y in range(H):
        for x in range(W):
            dist_sq = (x - center_x) ** 2 + (y - center_y) ** 2
            if dist_sq <= radius ** 2:
                anomaly_mask[0, y, x] = 1.0
                if C == 1:
                    corrupted_img[0, y, x] = blob_color
                else:
                    for c in range(C):
                        corrupted_img[c, y, x] = blob_color[c]

    return corrupted_img, anomaly_mask

class DRAEMDatasetWithCorruptionPool(Dataset):
    """
    A dataset class for DRÆM that loads normal patches from a directory, applies a base transform,
    then applies a 'corruption_transform' to produce (original, corrupted, mask) triplets for training.
    """
    def __init__(
            self,
            normal_folder: str,
            base_transform: Optional[Callable],
            corruption_pool: list,
    ):
        """
        Args:
            normal_folder (str): Folder containing normal patch images (e.g., .png).
            base_transform (Callable, optional): Transform applied to the loaded image 
                                                 before corruption (e.g. Resize, ToTensor).
            corruption_pool: A corruption pool containing functions that take a Tensor
        """
        super().__init__()
        self.normal_folder = normal_folder
        self.image_paths = sorted([
            os.path.join(self.normal_folder, f)
            for f in os.listdir(self.normal_folder)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.base_transform = base_transform
        self.corruption_pool = corruption_pool

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        pil_img = Image.open(img_path)

        # 1) Base transform: e.g. convert to tensor, normalization, etc.
        orig_patch = self.base_transform(pil_img)  # e.g. shape [C, H, W]
        
        # 2) Apply corruption to produce (corrupted_patch, anomaly_mask)
        corruption_fn = random.choice(self.corruption_pool)
        corrupted_patch, anomaly_mask = corruption_fn(orig_patch)

        # Return (original, corrupted, mask)
        return orig_patch, corrupted_patch, anomaly_mask


class DRAEMDataset(Dataset):
    """
    A dataset class for DRÆM that loads normal patches from a directory, applies a base transform,
    then applies a 'corruption_transform' to produce (original, corrupted, mask) triplets for training.
    """
    def __init__(
            self,
            normal_folder: str,
            base_transform: Optional[Callable] = None,
            corruption_transform: Optional[Callable] = None,
    ):
        """
        Args:
            normal_folder (str): Folder containing normal patch images (e.g., .png).
            base_transform (Callable, optional): Transform applied to the loaded image 
                                                 before corruption (e.g. Resize, ToTensor).
            corruption_transform (Callable, optional): A function that takes a Tensor 
                                                      and returns (corrupted_tensor, mask_tensor).
                                                      If None, a simple random blob transform is used.
        """
        super().__init__()
        self.normal_folder = normal_folder
        self.image_paths = sorted([
            os.path.join(self.normal_folder, f)
            for f in os.listdir(self.normal_folder)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.base_transform = base_transform
        self.corruption_transform = corruption_transform or random_blob_corruption

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        pil_img = Image.open(img_path)

        # 1) Base transform: e.g. convert to tensor, normalization, etc.
        if self.base_transform:
            orig_patch = self.base_transform(pil_img)  # e.g. shape [C, H, W]
        else:
            # default: just ToTensor
            orig_patch = T.ToTensor()(pil_img)

        # 2) Apply corruption to produce (corrupted_patch, anomaly_mask)
        corrupted_patch, anomaly_mask = self.corruption_transform(orig_patch)

        # Return (original, corrupted, mask)
        return orig_patch, corrupted_patch, anomaly_mask

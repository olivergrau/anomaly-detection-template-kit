# preprocess.py

from typing import List
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
import numpy as np
from codebase.patching_inference import InferencePatchCreator

def preprocess_patch(patch: np.ndarray, normalize: bool = False) -> torch.Tensor:
    """
    Converts a 2D NumPy patch into a torch tensor [1, 256, 256], optionally normalized.
    """
    pil_image = Image.fromarray(patch)

    tfms = transforms.Compose([
        transforms.ToTensor(),  # Converts [H, W] to [1, H, W] with values in [0, 1]
        transforms.Normalize([0.5], [0.5]) if normalize else transforms.Lambda(lambda x: x)
    ])

    return tfms(pil_image)

def preprocess_full_images(
    image_paths: List[str],
    normalize: bool = False,
    patch_size=(256, 256)
) -> List[torch.Tensor]:
    """
    Takes a list of full-size image paths and returns a list of torch tensors (patches).
    """
    creator = InferencePatchCreator(patch_size=patch_size)
    
    all_patches_np = creator.get_patches_from_images([Path(p) for p in image_paths])
    all_tensors = [preprocess_patch(patch, normalize=normalize) for patch in all_patches_np]
    
    return all_tensors

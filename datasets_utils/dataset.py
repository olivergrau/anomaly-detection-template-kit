import os
from typing import Optional, Literal
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps  # Import ImageOps for histogram equalization

class FabricPatchDataset(Dataset):
    def __init__(
            self,
            image_dir: str,
            mask_dir: Optional[str] = None,
            mode: Literal["train", "test"] = "train",
            normalize: Literal["zero-one", "z-norm"] = "zero-one",
            augment: bool = False,
            image_size: Optional[int] = None,
            fabric_code: Optional[str] = None,
            use_histogram_equalization: bool = False,
            repeat_3_channels: bool = False,
    ):
        """
        PyTorch Dataset for anomaly detection patch images with fabric code filtering.
        
        Args:
            image_dir (str): Directory containing image patches.
            mask_dir (Optional[str]): Directory containing mask patches (required for test mode).
            mode (str): 'train' or 'test'.
            normalize (str): 'zero-one' or 'z-norm'.
            augment (bool): Apply augmentations in training.
            image_size (Optional[int]): Resize patches (assumes square).
            fabric_code (Optional[str]): Fabric code filter (e.g., "00042"). If provided, only images
                                         with this fabric code in their filename (as _{fabric_code}_) will be used.
        """
        self.mode = mode
        self.normalize = normalize
        self.augment = augment
        self.image_size = image_size
        self.fabric_code = fabric_code
        self.use_histogram_equalization = use_histogram_equalization
        self.repeat_3_channels = repeat_3_channels
        
        # Load and sort all image files
        all_image_files = sorted([
            os.path.join(root, fname)
            for root, _, files in os.walk(image_dir)
            for fname in files
            if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        # Filter images based on fabric_code if provided
        if self.fabric_code is not None:
            self.image_paths = [
                p for p in all_image_files if f"_{self.fabric_code}_" in os.path.basename(p)
            ]
        else:
            self.image_paths = all_image_files

        if self.mode == 'test':
            assert mask_dir is not None, "mask_dir is required in test mode"
            all_mask_files = sorted([
                os.path.join(root, fname)
                for root, _, files in os.walk(mask_dir)
                for fname in files
                if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
            ])
            if self.fabric_code is not None:
                self.mask_paths = [
                    p for p in all_mask_files if f"_{self.fabric_code}_" in os.path.basename(p)
                ]
            else:
                self.mask_paths = all_mask_files
            assert len(self.image_paths) == len(self.mask_paths), "Mismatch in number of image and mask patches"

        self.transform_img = self._build_image_transforms()
        self.transform_mask = transforms.ToTensor()  # Only convert mask to tensor

    def _build_image_transforms(self):
        import numpy as np
        import cv2
    
        def apply_clahe(pil_img):
            """Apply CLAHE to a PIL grayscale image using OpenCV"""
            img_np = np.array(pil_img)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            equalized_np = clahe.apply(img_np)
            return Image.fromarray(equalized_np)
    
        tfms = []
    
        if self.image_size:
            tfms.append(transforms.Resize((self.image_size, self.image_size)))

        tfms.append(transforms.Grayscale(num_output_channels=1))
        
        # Apply CLAHE instead of global histogram equalization
        if self.use_histogram_equalization:
            tfms.append(transforms.Lambda(apply_clahe))
            
        # Convert image to grayscale
        if self.repeat_3_channels:
            tfms.append(transforms.Grayscale(num_output_channels=3))
        
        # Convert image to tensor
        tfms.append(transforms.ToTensor())
    
        if self.normalize == 'z-norm':
            tfms.append(transforms.Normalize(mean=[0.5], std=[0.5]))
    
        if self.augment and self.mode == 'train':
            aug = transforms.RandomApply([
                transforms.RandomHorizontalFlip(p=0.5),
                # Add other augmentations here if needed
            ], p=0.7)
            tfms = [aug] + tfms
    
        return transforms.Compose(tfms)


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path)
        x = self.transform_img(img)

        if self.mode == 'train':
            return x  # For training, only return the image

        # Test mode: return image, mask, and a binary label (1 if defect present)
        mask_path = self.mask_paths[idx]
        mask = Image.open(mask_path)
        y_mask = self.transform_mask(mask)  # remains in [0, 1]
        y_patch = int(y_mask.max() > 0)  # binary label: defect present if any pixel > 0

        return x, y_mask, y_patch, os.path.basename(img_path), idx

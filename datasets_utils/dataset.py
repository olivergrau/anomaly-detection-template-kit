import os
from typing import Optional, Literal
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class AnomalyPatchDataset(Dataset):
    def __init__(
            self,
            image_dir: str,
            mask_dir: Optional[str] = None,
            mode: Literal["train", "test"] = "train",
            normalize: Literal["zero-one","z-norm"] = "zero-one",
            augment: bool = False,
            image_size: Optional[int] = None
    ):
        """
        PyTorch Dataset for anomaly detection patch images (with optional masks).

        Args:
            image_dir (str): Directory containing image patches.
            mask_dir (str, optional): Directory containing mask patches (required for test mode).
            mode (str): 'train' or 'test'.
            normalize (str): 'zero-one' or 'z-norm'.
            augment (bool): Apply augmentations in training.
            image_size (int, optional): Resize patches (assumes square).
        """
        self.mode = mode
        self.normalize = normalize
        self.augment = augment
        self.image_size = image_size

        self.image_paths = sorted([
            os.path.join(image_dir, fname)
            for fname in os.listdir(image_dir)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

        if self.mode == 'test':
            assert mask_dir is not None, "mask_dir is required in test mode"
            self.mask_paths = sorted([
                os.path.join(mask_dir, fname)
                for fname in os.listdir(mask_dir)
                if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
            ])
            assert len(self.image_paths) == len(self.mask_paths), "Mismatch in number of image and mask patches"

        self.transform_img = self._build_image_transforms()
        self.transform_mask = transforms.ToTensor()  # Only convert to tensor

    def _build_image_transforms(self):
        tfms = []

        if self.image_size:
            tfms.append(transforms.Resize((self.image_size, self.image_size)))

        tfms.append(transforms.Grayscale(num_output_channels=1))
        tfms.append(transforms.ToTensor())  # Converts to [0, 1]

        if self.normalize == 'z-norm':
            tfms.append(transforms.Normalize(mean=[0.5], std=[0.5]))

        if self.augment and self.mode == 'train':
            aug = transforms.RandomApply([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomAffine(degrees=3, translate=(0.01, 0.01))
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
            return x, 0  # label is always 0 (normal)

        # test mode with mask
        mask_path = self.mask_paths[idx]
        mask = Image.open(mask_path)
        y_mask = self.transform_mask(mask)  # still [0, 1]

        y_patch = int(y_mask.max() > 0)  # binary label
        return x, y_mask, y_patch
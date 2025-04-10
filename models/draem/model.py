import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim
import torchvision.models as models
import torch

def fft_loss(pred, target):
    """
    Computes L1 loss between magnitude spectra (real-only) to avoid complex gradients.
    """
    # Ensure float and contiguous for safety
    pred = pred.float().contiguous()
    target = target.float().contiguous()

    # Apply FFT
    pred_fft = torch.fft.fft2(pred)
    target_fft = torch.fft.fft2(target)

    # Convert to magnitude squared (guaranteed real)
    pred_mag = torch.real(pred_fft * torch.conj(pred_fft))
    target_mag = torch.real(target_fft * torch.conj(target_fft))

    # Stabilize with log1p
    pred_log = torch.log1p(pred_mag)
    target_log = torch.log1p(target_mag)

    # Final real-valued L1 loss
    return torch.mean(torch.abs(pred_log - target_log))


class FFTMSESSIMLoss(nn.Module):
    def __init__(self, msessim_weight=0.7, fft_weight=0.3, mse_weight=0.8, ssim_weight=0.2):
        super().__init__()
        from models.draem.model import MSESSIMLoss
        
        self.msessim = MSESSIMLoss(mse_weight=mse_weight, ssim_weight=ssim_weight, return_components=True)
        self.fft_weight = fft_weight
        self.msessim_weight = msessim_weight

    def forward(self, pred, target):
        loss_pixel, mse, ssim = self.msessim(pred, target)
        loss_freq = fft_loss(pred, target)
        
        return self.msessim_weight * loss_pixel + self.fft_weight * loss_freq, mse, ssim, loss_freq


class MSESSIMLoss(nn.Module):
    def __init__(self, mse_weight=0.5, ssim_weight=0.5, return_components=True, data_range=1.0):
        """
        Combines MSE Loss and SSIM Loss for image reconstruction tasks.

        Args:
            mse_weight (float): Weight for MSE loss.
            ssim_weight (float): Weight for SSIM loss.
            return_components (bool): If True, returns (combined, mse, ssim)
            data_range (float): Value range of images (1.0 if normalized [0,1])
        """
        super().__init__()
        self.mse_weight = mse_weight
        self.ssim_weight = ssim_weight
        self.return_components = return_components
        self.data_range = data_range

    def forward(self, inputs, targets):
        mse = F.mse_loss(inputs, targets)
        ssim_val = ssim(inputs, targets, data_range=self.data_range, size_average=True)
        ssim_loss = 1 - ssim_val  # SSIM is similarity; we want a loss

        combined = self.mse_weight * mse + self.ssim_weight * ssim_loss

        if self.return_components:
            return combined, mse, ssim_loss
        else:
            return combined

class BCEFocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0, bce_weight=0.5, focal_weight=0.5, return_components=True):
        """
        Combines Binary Cross Entropy (BCE) and Focal Loss (for the segmentation network).
        
        Args:
            alpha (float): Alpha for Focal Loss (foreground emphasis).
            gamma (float): Gamma for focusing parameter.
            bce_weight (float): Weight for BCE in the combined loss.
            focal_weight (float): Weight for Focal loss in the combined loss.
            return_components (bool): If True, returns (combined, bce, focal)
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.return_components = return_components

    def forward(self, inputs, targets):
        # BCE
        bce = F.binary_cross_entropy(inputs, targets)

        # Focal
        bce_per_pixel = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_per_pixel)
        focal = self.alpha * (1 - pt) ** self.gamma * bce_per_pixel
        focal = focal.mean()

        combined = self.bce_weight * bce + self.focal_weight * focal

        if self.return_components:
            return combined, bce, focal
        else:
            return combined

class DRAEM(nn.Module):
    def __init__(self,
                 recon_channels=(1, 1),
                 segm_input_channels=131,  # 3 (corrupted, reconstruction, residual) + 128 (deep recon features)
                 segm_features=[16, 32, 64]):
        """
        DRAEM model combining a reconstruction U-Net and segmentation head with feature fusion.
        Args:
            recon_channels (tuple): Input/output channels for reconstruction network.
            segm_input_channels (int): Input channels for segmentation head. Default is 131 (3 + 128).
            segm_features (list): Feature sizes for the segmentation head.
        """
        super().__init__()
        self.reconstruction_net = ReconstructionUNet(
            in_channels=recon_channels[0],
            out_channels=recon_channels[1]
        )
        self.segmentation_net = SegmentationHead(
            in_channels=segm_input_channels,  # now 131 channels after fusion
            features=segm_features,
            dropout_prob=0.2,
            dilation=2
        )

    def forward(self, x_corrupted: torch.Tensor):
        """
        Args:
            x_corrupted (Tensor): Corrupted input image [B, 1, H, W]
        Returns:
            Tuple:
                x_reconstructed [B, 1, H, W]
                anomaly_mask_pred [B, 1, H, W]
        """
        # Get reconstruction and deep features from the reconstruction network.
        x_reconstructed, deep_features = self.reconstruction_net(x_corrupted)
        residual = torch.abs(x_corrupted - x_reconstructed)

        # Standard segmentation input: concatenate the corrupted image, its reconstruction, and the residual.
        seg_input = torch.cat([x_corrupted, x_reconstructed, residual], dim=1)  # [B, 3, H, W]

        # Upsample deep features from the reconstruction network to match spatial size.
        deep_features_upsampled = F.interpolate(deep_features, size=x_corrupted.shape[2:], mode='bilinear', align_corners=False)

        # Fuse by concatenating the standard segmentation input with the upsampled deep features.
        seg_input_fused = torch.cat([seg_input, deep_features_upsampled], dim=1)  # [B, 3+128, H, W]

        anomaly_mask_pred = self.segmentation_net(seg_input_fused)

        return x_reconstructed, anomaly_mask_pred

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Inference-only method: returns binary anomaly mask prediction.
        Args:
            x (Tensor): Input image [B, 1, H, W]
            threshold (float): Threshold for binarizing output mask.
        Returns:
            Tensor: Binary mask [B, 1, H, W]
        """
        self.eval()
        with torch.no_grad():
            _, mask_pred = self.forward(x)
            mask_bin = (mask_pred > threshold).float()

        return mask_bin


class ReconstructionUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        # ===== Encoder =====
        self.enc1 = self.double_conv(in_channels, 32)
        self.enc2 = self.double_conv(32, 64)
        self.enc3 = self.double_conv(64, 128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ===== Decoder =====
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.double_conv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self.double_conv(64, 32)
        self.output_layer = nn.Conv2d(32, out_channels, kernel_size=1)

    def double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)                  # [B, 32, H, W]
        x2 = self.enc2(self.pool(x1))        # [B, 64, H/2, W/2]
        x3 = self.enc3(self.pool(x2))        # [B, 128, H/4, W/4]

        # Decoder
        x = self.up1(x3)                   # [B, 64, H/2, W/2]
        x = torch.cat([x, x2], dim=1)
        x = self.dec1(x)
        x = self.up2(x)                    # [B, 32, H, W]
        x = torch.cat([x, x1], dim=1)
        x = self.dec2(x)

        out = self.output_layer(x)
        
        # Return both the reconstruction and the deep features from the encoder (x3)
        return out, x3


class SegmentationHead(nn.Module):
    def __init__(self, in_channels=131, features=[16, 32, 64], dropout_prob=0.0, dilation=2):
        """
        Modified segmentation head with an extra dilated convolution block to increase the receptive field.
        Args:
            in_channels (int): Number of input channels after fusion.
            features (list): Feature map sizes for the encoder stages.
            dropout_prob (float): Dropout probability.
            dilation (int): Dilation rate for the extra block.
        """
        super().__init__()

        # Encoder: three downsampling stages
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, features[0], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features[0]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(features[0], features[1], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features[1]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(features[1], features[2], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features[2]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        )

        # Extra block with dilated convolutions (no further downsampling)
        self.enc_dilated = nn.Sequential(
            nn.Conv2d(features[2], features[2], kernel_size=3, stride=1,
                      padding=dilation, dilation=dilation),
            nn.BatchNorm2d(features[2]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob) if dropout_prob > 0 else nn.Identity()
        )

        # Decoder with skip connections (U-Net style)
        self.up1 = nn.ConvTranspose2d(features[2], features[1], kernel_size=3, stride=2,
                                      padding=1, output_padding=1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(features[1]*2, features[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(features[1]),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.ConvTranspose2d(features[1], features[0], kernel_size=3, stride=2,
                                      padding=1, output_padding=1)
        self.dec2 = nn.Sequential(
            nn.Conv2d(features[0]*2, features[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(features[0]),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.ConvTranspose2d(features[0], features[0], kernel_size=3, stride=2,
                                      padding=1, output_padding=1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(features[0], 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)           # [B, f0, H/2, W/2]
        e2 = self.enc2(e1)          # [B, f1, H/4, W/4]
        e3 = self.enc3(e2)          # [B, f2, H/8, W/8]
        ed = self.enc_dilated(e3)   # [B, f2, H/8, W/8] with larger receptive field

        # Decoder with skip connections
        d1 = self.up1(ed)           # [B, f1, H/4, W/4]
        d1 = torch.cat([d1, e2], dim=1)  # [B, 2*f1, H/4, W/4]
        d1 = self.dec1(d1)

        d2 = self.up2(d1)           # [B, f0, H/2, W/2]
        d2 = torch.cat([d2, e1], dim=1)  # [B, 2*f0, H/2, W/2]
        d2 = self.dec2(d2)

        d3 = self.up3(d2)           # [B, f0, H, W]
        out = self.out_conv(d3)

        return out

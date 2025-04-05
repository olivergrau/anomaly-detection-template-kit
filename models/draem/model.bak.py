import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceBCELoss(nn.Module):
    def __init__(self, alpha=0.5, smooth=1e-6):
        """
        Combines Dice Loss and Binary Cross Entropy (BCE) Loss.
        Args:
            alpha (float): Weight for BCE loss. (1 - alpha) is weight for Dice.
            smooth (float): Smoothing to avoid division by zero in Dice.
        """
        super().__init__()
        self.alpha = alpha
        self.smooth = smooth
        self.bce = nn.BCELoss()

    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        # Dice coefficient
        intersection = (preds * targets).sum()
        dice_score = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        dice_loss = 1. - dice_score
        
        # BCE Loss
        bce_loss = self.bce(preds, targets)
        
        # Combined loss
        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss


class DRAEM(nn.Module):
    def __init__(self,
                 recon_channels=(1, 1),
                 segm_input_channels=3,  # Changed: segmentation head now expects 3-channel input
                 segm_features=[16, 32, 64]):
        """
        DRAEM model combining a reconstruction U-Net and segmentation head.
        Args:
            recon_channels (tuple): Input/output channels for reconstruction network.
            segm_channels (tuple): Input/output channels for segmentation head. Now expects 3 channels.
            segm_features (list): Feature sizes for the segmentation head.
        """
        super().__init__()
        self.reconstruction_net = ReconstructionUNet(
            in_channels=recon_channels[0],
            out_channels=recon_channels[1]
        )
        self.segmentation_net = SegmentationHead(
            in_channels=segm_input_channels,  # Now 3 channels            
            features=segm_features,
            dropout_prob=0.2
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
        x_reconstructed = self.reconstruction_net(x_corrupted)
        residual = torch.abs(x_corrupted - x_reconstructed)
        
        # Concatenate the corrupted image, its reconstruction, and the residual to form a 3-channel input.
        seg_input = torch.cat([x_corrupted, x_reconstructed, residual], dim=1)  # [B, 3, H, W]
        anomaly_mask_pred = self.segmentation_net(seg_input)
        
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
            x_recon, mask_pred = self.forward(x)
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
        
        # return torch.sigmoid(self.output_layer(x))
        return self.output_layer(x) # sigmoid here?


class SegmentationHead(nn.Module):
    def __init__(self, in_channels=3, features=[16, 32, 64], dropout_prob=0.0):
        """
        Segmentation head with configurable dropout, strided convolution encoder, and a U-Net style decoder with skip connections.
        Args:
            in_channels (int): Input channels (now 3 for corrupted, reconstruction, and residual).
            features (list): List of feature map sizes per encoder stage.
            dropout_prob (float): Dropout probability (0.0 disables dropout).
        """
        super().__init__()
        
        # Encoder using strided convolutions instead of MaxPool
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
        
        # Decoder with skip connections (U-Net style)
        self.up1 = nn.ConvTranspose2d(features[2], features[1], kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(features[1]*2, features[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(features[1]),
            nn.ReLU(inplace=True)
        )
        
        self.up2 = nn.ConvTranspose2d(features[1], features[0], kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec2 = nn.Sequential(
            nn.Conv2d(features[0]*2, features[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(features[0]),
            nn.ReLU(inplace=True)
        )
        
        self.up3 = nn.ConvTranspose2d(features[0], features[0], kernel_size=3, stride=2, padding=1, output_padding=1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(features[0], 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)  # [B, f0, H/2, W/2]
        e2 = self.enc2(e1) # [B, f1, H/4, W/4]
        e3 = self.enc3(e2) # [B, f2, H/8, W/8]
        
        # Decoder with skip connections
        d1 = self.up1(e3)  # [B, f1, H/4, W/4]
        d1 = torch.cat([d1, e2], dim=1)  # [B, 2*f1, H/4, W/4]
        d1 = self.dec1(d1)
        d2 = self.up2(d1)  # [B, f0, H/2, W/2]
        d2 = torch.cat([d2, e1], dim=1)  # [B, 2*f0, H/2, W/2]
        d2 = self.dec2(d2)
        d3 = self.up3(d2)  # [B, f0, H, W]
        out = self.out_conv(d3)
        
        return out

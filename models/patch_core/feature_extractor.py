import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import resnet50, ResNet50_Weights, resnet34, ResNet34_Weights
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
import torch.nn.functional as F

class DINOv2FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # Load the pretrained ViT-B/16 model
        self.model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)        
        self.model.eval()
        
        # Disable gradients for feature extraction.
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        # x shape: [B, 3, 224, 224]
        B = x.shape[0]
        with torch.no_grad():
            # 1. Compute patch embeddings via conv_proj: [B, 768, 14, 14]
            x = self.model.conv_proj(x)
            
            # 2. Flatten and transpose: [B, 196, 768]
            x = x.flatten(2).transpose(1, 2)
            
            # 3. Get the class token (named 'class_token') and expand to batch size
            cls_token = self.model.class_token.expand(B, -1, -1)  # shape: [B, 1, 768]
            
            # 4. Concatenate class token with patch tokens: [B, 197, 768]
            x = torch.cat((cls_token, x), dim=1)
            
            # 5. Add positional embeddings
            x = x + self.model.encoder.pos_embedding
            
            # 6. Apply dropout if defined
            x = self.model.encoder.dropout(x)
            
            # 7. Pass through the encoder layers
            for layer in self.model.encoder.layers:
                x = layer(x)
            
            # 8. Apply the final layer normalization
            x = self.model.encoder.ln(x)
            
            # 9. Exclude the class token and return patch tokens
            patch_tokens = x[:, 1:, :]
        
        return patch_tokens

class ConvNeXt_FeatureExtractor(nn.Module):
    def __init__(self, target_layer='features.3'):
        super().__init__()

        self.model = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

        self._feature = None
        self.target_layer = target_layer

        # Register a forward hook on the selected layer
        layer = dict([*self.model.named_modules()])[target_layer]
        layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self._feature = output  # feature map: [B, C, H, W]

    def forward(self, x):
        _ = self.model(x)
        return self._feature

class ResNet34_MultiFeatureExtractor(nn.Module):
    def __init__(self, fuse_layer3: bool = False):
        """
        Initializes a ResNet34 feature extractor that fuses layer1 and layer2
        features always, and optionally fuses layer3 features.

        - layer1 features are from early stages and typically have higher spatial resolution.
        - layer2 features (the original target) are used as the baseline.
        - layer3 features (if fused) are upsampled to layer2 resolution.

        The fusion is performed by aligning the spatial dimensions to that of layer2 
        and concatenating the feature maps along the channel dimension.

        Args:
            fuse_layer3 (bool): Whether to fuse layer3 with layer1 and layer2.
        """
        super().__init__()
        self.fuse_layer3 = fuse_layer3

        # Load a pretrained ResNet34
        self.model = resnet34(weights=ResNet34_Weights.DEFAULT)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Dictionary to store hook outputs
        self.features = {}

        # Register hooks for layer1 and layer2 (always)
        layer1 = dict(self.model.named_modules())["layer1"]
        layer1.register_forward_hook(self._get_hook("layer1"))
        
        layer2 = dict(self.model.named_modules())["layer2"]
        layer2.register_forward_hook(self._get_hook("layer2"))
        
        # Optionally register a hook for layer3
        if self.fuse_layer3:
            layer3 = dict(self.model.named_modules())["layer3"]
            layer3.register_forward_hook(self._get_hook("layer3"))
    
    def _get_hook(self, layer_name: str):
        def hook(module, input, output):
            self.features[layer_name] = output  # Save output feature map
        return hook

    def forward(self, x):
        """
        Forward pass. Extracts features via:
        - layer1: high-resolution, low-level details.
        - layer2: mid-level features (baseline).
        - (Optionally) layer3: deeper features.
        
        To fuse, the feature maps from layer1 (and layer3, if used) are resized to
        match the spatial dimensions of layer2, then concatenated along the channel axis.

        Args:
            x (Tensor): Input tensor of shape [B, 3, H, W]

        Returns:
            Tensor: Fused feature map of shape [B, C_fused, H2, W2], where
                    C_fused = C_layer1_downsampled + C_layer2 [+ C_layer3_up] if fuse_layer3 is True.
        """
        # Reset stored features and forward pass through ResNet34
        self.features = {}
        _ = self.model(x)

        # Extract layer1 and layer2 features
        feature1 = self.features.get("layer1")  # Expected shape: [B, C1, H1, W1]
        feature2 = self.features.get("layer2")  # Expected shape: [B, C2, H2, W2]
        if feature1 is None or feature2 is None:
            raise RuntimeError("Failed to capture features from layer1 and/or layer2.")

        # Align feature1 to layer2's spatial resolution (downsample layer1)
        if feature1.shape[2:] != feature2.shape[2:]:
            feature1_down = F.interpolate(feature1, size=feature2.shape[2:], mode="bilinear", align_corners=False)
        else:
            feature1_down = feature1

        # Fuse layer1_down and layer2 features
        fused_features = torch.cat([feature1_down, feature2], dim=1)
        
        # Optionally, fuse layer3 features
        if self.fuse_layer3:
            feature3 = self.features.get("layer3")
            if feature3 is None:
                raise RuntimeError("Failed to capture features from layer3.")
            # Layer3 normally has a lower spatial resolution; upsample it to layer2's dimensions.
            if feature3.shape[2:] != feature2.shape[2:]:
                feature3_up = F.interpolate(feature3, size=feature2.shape[2:], mode="bilinear", align_corners=False)
            else:
                feature3_up = feature3
            fused_features = torch.cat([fused_features, feature3_up], dim=1)

        return fused_features


class ResNet34_FeatureExtractor(nn.Module):
    def __init__(self, target_layer='layer2'):
        super().__init__()

        self.model = resnet34(weights=ResNet34_Weights.DEFAULT)
        self.model.eval()

        # Disable gradient tracking
        for param in self.model.parameters():
            param.requires_grad = False

        self._feature = None
        self.target_layer = target_layer

        # Register hook
        layer = dict([*self.model.named_modules()])[target_layer]
        layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self._feature = output  # Will be of shape [B, C, H, W]

    def forward(self, x):
        _ = self.model(x)
        
        return self._feature  # Return only the selected feature map
    
class ResNet50_FeatureExtractor(nn.Module):
    def __init__(self, target_layer='layer2'):
        super().__init__()

        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.model.eval()

        # Disable gradient tracking
        for param in self.model.parameters():
            param.requires_grad = False

        self._feature = None
        self.target_layer = target_layer

        # Register hook
        layer = dict([*self.model.named_modules()])[target_layer]
        layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self._feature = output  # Will be of shape [B, C, H, W]

    def forward(self, x):
        _ = self.model(x)
        return self._feature  # Return only the selected feature map

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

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

        #for name, module in self.model.features[3].named_modules():
        #    print(f"features.3.{name}")


    def _hook_fn(self, module, input, output):
        self._feature = output  # feature map: [B, C, H, W]

    def forward(self, x):
        _ = self.model(x)
        return self._feature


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

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import convnext_base, ConvNeXt_Base_Weights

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

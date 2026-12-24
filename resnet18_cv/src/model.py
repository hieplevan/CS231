"""ResNet-18 Transfer Learning model definition for 3-class brain tumor classification."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes: int = 3, dropout: float = 0.4) -> nn.Module:
    """Load ImageNet-pretrained ResNet-18 and replace the final classification head."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model

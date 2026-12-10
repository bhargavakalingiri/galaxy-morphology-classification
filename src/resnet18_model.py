
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Galaxy(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):

        super().__init__()

        # Load ResNet18 with pretrained ImageNet weights
        weights = ResNet18_Weights.DEFAULT if pretrained else None

        self.model = resnet18(weights=weights)

        # Replace the original ImageNet classifier
        input_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):

        return self.model(x)

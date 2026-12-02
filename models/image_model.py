
import torch
import torch.nn as nn
from torchvision import models


class ImageModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = models.resnet50(weights=weights)

        # Убираем последний классификационный слой
        self.backbone.fc = nn.Identity()

        # Размер вектора признаков ResNet50
        self.feature_dim = 2048

    def forward(self, images):
        features = self.backbone(images)
        return features

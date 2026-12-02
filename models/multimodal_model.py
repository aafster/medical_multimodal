
import torch
import torch.nn as nn

from models.image_model import ImageModel
from models.text_model import TextModel


class MultimodalModel(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        # Ветка анализа рентгеновских изображений
        self.image_model = ImageModel(
            pretrained=pretrained
        )

        # Ветка анализа медицинского текста
        self.text_model = TextModel(
            pretrained=pretrained
        )

        # Размеры векторов признаков
        image_dim = self.image_model.feature_dim
        text_dim = self.text_model.feature_dim

        # Объединение признаков двух модальностей
        self.classifier = nn.Sequential(
            nn.Linear(image_dim + text_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    def forward(
        self,
        images,
        input_ids,
        attention_mask
    ):

        # Получаем признаки изображения
        image_features = self.image_model(images)

        # Получаем признаки текста
        text_features = self.text_model(
            input_ids,
            attention_mask
        )

        # Объединяем признаки
        combined_features = torch.cat(
            [image_features, text_features],
            dim=1
        )

        # Классификация
        output = self.classifier(combined_features)

        return output

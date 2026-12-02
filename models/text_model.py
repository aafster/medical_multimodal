
import torch
import torch.nn as nn
from transformers import AutoModel


class TextModel(nn.Module):
    def __init__(
        self,
        model_name="distilbert-base-uncased",
        pretrained=True
    ):
        super().__init__()

        if pretrained:
            self.backbone = AutoModel.from_pretrained(model_name)
        else:
            raise ValueError(
                "Для этой модели требуется предварительно "
                "обученный DistilBERT."
            )

        self.feature_dim = self.backbone.config.hidden_size

        self.dropout = nn.Dropout(0.2)

    def forward(self, input_ids, attention_mask):

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Берём представление первого токена
        features = outputs.last_hidden_state[:, 0, :]

        features = self.dropout(features)

        return features

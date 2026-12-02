
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from models.multimodal_model import MultimodalModel


# ============================================================
# НАСТРОЙКИ
# ============================================================

CSV_PATH = BASE_DIR / "data" / "metadata.csv"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "multimodal_best.pth"
RESULTS_DIR = BASE_DIR / "results"

MODEL_NAME = "distilbert-base-uncased"

IMAGE_SIZE = 224
MAX_LENGTH = 64
BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATASET
# ============================================================

class MedicalDataset(Dataset):

    def __init__(self, dataframe, tokenizer):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = BASE_DIR / row["image_path"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        text = str(row["indication"])

        if text.lower() == "nan":
            text = ""

        encoding = self.tokenizer(
            text,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "image": image,
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(
                int(row["label"]),
                dtype=torch.long
            )
        }


# ============================================================
# РАЗДЕЛЕНИЕ ДАННЫХ
# ============================================================

def get_test_data(dataframe):

    splitter_1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, temp_idx = next(
        splitter_1.split(
            dataframe,
            groups=dataframe["study_id"]
        )
    )

    temp_df = dataframe.iloc[temp_idx].copy()

    splitter_2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter_2.split(
            temp_df,
            groups=temp_df["study_id"]
        )
    )

    return temp_df.iloc[test_idx].copy()


# ============================================================
# МАТРИЦА ОШИБОК
# ============================================================

def plot_confusion_matrix(targets, predictions):

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Abnormal"],
        yticklabels=["Normal", "Abnormal"]
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ============================================================
# ROC-КРИВАЯ
# ============================================================

def plot_roc_curve(targets, probabilities):

    fpr, tpr, thresholds = roc_curve(
        targets,
        probabilities
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC curve (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "roc_curve.png",
        dpi=300
    )

    plt.close()

    return roc_auc


# ============================================================
# ГРАФИК МЕТРИК
# ============================================================

def plot_metrics(metrics):

    names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Macro F1"
    ]

    values = [
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["macro_f1"]
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(names, values)

    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Classification Metrics")

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "metrics.png",
        dpi=300
    )

    plt.close()


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ОЦЕНКА МУЛЬТИМОДАЛЬНОЙ МОДЕЛИ")
    print("=" * 60)

    print("Устройство:", DEVICE)

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # Загружаем данные
    dataframe = pd.read_csv(CSV_PATH)

    dataframe = dataframe.dropna(
        subset=["image_path", "study_id", "label"]
    ).copy()

    dataframe["label"] = dataframe["label"].astype(int)

    test_df = get_test_data(dataframe)

    print("\nРазмер тестовой выборки:", len(test_df))

    # Загружаем контрольную точку
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    threshold = checkpoint["threshold"]

    print("Порог классификации:", threshold)

    # Загружаем токенизатор
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    dataset = MedicalDataset(
        test_df,
        tokenizer
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Создаём модель
    # pretrained=True необходимо для корректной инициализации DistilBERT.
    # Далее загружаем веса уже обученной модели из checkpoint.
    model = MultimodalModel(
        num_classes=2,
        pretrained=True
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    targets = []
    probabilities = []

    print("\nВыполняется классификация...")

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(DEVICE)
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(
                    images,
                    input_ids,
                    attention_mask
                )

            probs = torch.softmax(
                outputs.float(),
                dim=1
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy()
            )

            targets.extend(
                batch["label"].numpy()
            )

    targets = np.array(targets)
    probabilities = np.array(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Рассчитываем метрики
    metrics = {
        "accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "precision": float(
            precision_score(
                targets,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                targets,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                targets,
                predictions,
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0
            )
        )
    }

    # ROC-кривая
    roc_auc = plot_roc_curve(
        targets,
        probabilities
    )

    metrics["roc_auc"] = float(roc_auc)

    # Строим графики
    plot_confusion_matrix(
        targets,
        predictions
    )

    plot_metrics(metrics)

    # Отчёт классификации
    report = classification_report(
        targets,
        predictions,
        labels=[0, 1],
        target_names=["normal", "abnormal"],
        zero_division=0
    )

    print("\nИТОГОВЫЕ МЕТРИКИ:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nОтчёт классификации:")
    print(report)

    # Сохраняем метрики в JSON
    with open(
        RESULTS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Сохраняем текстовый отчёт
    with open(
        RESULTS_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\nВсе результаты сохранены в папке:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()

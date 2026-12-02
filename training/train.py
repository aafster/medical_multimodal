
import sys
import copy
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn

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
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from models.multimodal_model import MultimodalModel


# ============================================================
# НАСТРОЙКИ
# ============================================================

CSV_PATH = BASE_DIR / "data" / "metadata.csv"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

MODEL_NAME = "distilbert-base-uncased"

IMAGE_SIZE = 224
MAX_LENGTH = 64
BATCH_SIZE = 8
EPOCHS = 5

LEARNING_RATE = 0.00001
NUM_CLASSES = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# ПРЕОБРАЗОВАНИЕ ИЗОБРАЖЕНИЙ
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATASET
# ============================================================

class MedicalDataset(Dataset):

    def __init__(self, dataframe, tokenizer, transform):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform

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
# РАЗДЕЛЕНИЕ ПО ИССЛЕДОВАНИЯМ
# ============================================================

def split_dataset(dataframe):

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

    train_df = dataframe.iloc[train_idx].copy()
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

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    return train_df, val_df, test_df


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(targets, predictions):

    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision_score(
            targets, predictions, zero_division=0
        ),
        "recall": recall_score(
            targets, predictions, zero_division=0
        ),
        "f1": f1_score(
            targets, predictions, zero_division=0
        ),
        "macro_f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# ОБУЧЕНИЕ ИЛИ ПРОВЕРКА ОДНОЙ ЭПОХИ
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    scaler=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(DEVICE)
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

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

                loss = criterion(outputs, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item()

        probabilities = torch.softmax(outputs, dim=1)

        all_targets.extend(labels.cpu().tolist())
        all_probabilities.extend(
            probabilities[:, 1].detach().cpu().tolist()
        )

        if training and (batch_index + 1) % 100 == 0:
            print(
                f"Обработано батчей: "
                f"{batch_index + 1}/{len(loader)}"
            )

    return (
        total_loss / max(len(loader), 1),
        np.array(all_targets),
        np.array(all_probabilities)
    )


# ============================================================
# ПОДБОР ПОРОГА ПО ВАЛИДАЦИОННОЙ ВЫБОРКЕ
# ============================================================

def find_best_threshold(targets, probabilities):

    best_threshold = 0.5
    best_macro_f1 = -1

    for threshold in np.arange(0.20, 0.81, 0.02):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )

        if score > best_macro_f1:
            best_macro_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_macro_f1


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():

    print("=" * 60)
    print("УЛУЧШЕННОЕ ОБУЧЕНИЕ МУЛЬТИМОДАЛЬНОЙ МОДЕЛИ")
    print("=" * 60)

    print("Устройство:", DEVICE)

    if DEVICE.type == "cuda":
        print(
            "Видеокарта:",
            torch.cuda.get_device_name(0)
        )

    dataframe = pd.read_csv(CSV_PATH)

    dataframe = dataframe.dropna(
        subset=["image_path", "study_id", "label"]
    ).copy()

    dataframe["label"] = dataframe["label"].astype(int)

    train_df, val_df, test_df = split_dataset(dataframe)

    # Проверяем отсутствие пересечений исследований
    assert set(train_df.study_id).isdisjoint(
        set(val_df.study_id)
    )

    assert set(train_df.study_id).isdisjoint(
        set(test_df.study_id)
    )

    assert set(val_df.study_id).isdisjoint(
        set(test_df.study_id)
    )

    print("\nРазмеры выборок:")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    # Веса классов рассчитываются только по train
    class_counts = (
        train_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    class_weights = len(train_df) / (
        2 * class_counts.values
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nКоличество объектов по классам:")
    print(class_counts)

    print("\nВеса классов:")
    print(class_weights)

    # Токенизатор
    print("\nЗагрузка токенизатора...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Датасеты
    train_dataset = MedicalDataset(
        train_df,
        tokenizer,
        train_transform
    )

    val_dataset = MedicalDataset(
        val_df,
        tokenizer,
        eval_transform
    )

    test_dataset = MedicalDataset(
        test_df,
        tokenizer,
        eval_transform
    )

    # Загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Модель
    print("\nЗагрузка модели...")

    model = MultimodalModel(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    best_macro_f1 = -1.0
    best_state = None

    # ========================================================
    # ЦИКЛ ОБУЧЕНИЯ
    # ========================================================

    for epoch in range(EPOCHS):

        print("\n" + "=" * 60)
        print(f"ЭПОХА {epoch + 1}/{EPOCHS}")
        print("=" * 60)

        train_loss, train_targets, train_probs = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_targets, val_probs = run_epoch(
            model,
            val_loader,
            criterion
        )

        train_predictions = (
            train_probs >= 0.5
        ).astype(int)

        val_predictions = (
            val_probs >= 0.5
        ).astype(int)

        train_metrics = calculate_metrics(
            train_targets,
            train_predictions
        )

        val_metrics = calculate_metrics(
            val_targets,
            val_predictions
        )

        print("\nОбучающая выборка:")
        print(f"Loss: {train_loss:.4f}")

        for name, value in train_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nВалидационная выборка:")
        print(f"Loss: {val_loss:.4f}")

        for name, value in val_metrics.items():
            print(f"{name}: {value:.4f}")

        if val_metrics["macro_f1"] > best_macro_f1:

            best_macro_f1 = val_metrics["macro_f1"]

            best_state = copy.deepcopy(
                model.state_dict()
            )

            print("\nНовая лучшая модель!")

    if best_state is None:
        raise RuntimeError("Не удалось сохранить лучшую модель.")

    # ========================================================
    # ПОДБОР ПОРОГА НА VALIDATION
    # ========================================================

    model.load_state_dict(best_state)

    val_loss, val_targets, val_probs = run_epoch(
        model,
        val_loader,
        criterion
    )

    best_threshold, threshold_score = find_best_threshold(
        val_targets,
        val_probs
    )

    print("\nЛучший порог:", round(best_threshold, 3))
    print("Validation Macro F1:", round(threshold_score, 4))

    # ========================================================
    # ТЕСТИРОВАНИЕ
    # ========================================================

    print("\n" + "=" * 60)
    print("ИТОГОВОЕ ТЕСТИРОВАНИЕ")
    print("=" * 60)

    test_loss, test_targets, test_probs = run_epoch(
        model,
        test_loader,
        criterion
    )

    test_predictions = (
        test_probs >= best_threshold
    ).astype(int)

    test_metrics = calculate_metrics(
        test_targets,
        test_predictions
    )

    print("\nТестовые метрики:")

    print(f"Loss: {test_loss:.4f}")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nОтчёт классификации:")

    print(
        classification_report(
            test_targets,
            test_predictions,
            labels=[0, 1],
            target_names=["normal", "abnormal"],
            zero_division=0
        )
    )

    print("\nМатрица ошибок:")
    print(
        confusion_matrix(
            test_targets,
            test_predictions,
            labels=[0, 1]
        )
    )

    # ========================================================
    # СОХРАНЕНИЕ МОДЕЛИ
    # ========================================================

    checkpoint_path = (
        CHECKPOINT_DIR / "multimodal_best.pth"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "best_val_macro_f1": best_macro_f1,
            "threshold": best_threshold,
            "model_name": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "image_size": IMAGE_SIZE
        },
        checkpoint_path
    )

    print("\nЛучшая модель сохранена:")
    print(checkpoint_path)

    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()

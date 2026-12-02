
import sys
import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# ==================================================
# ПУТИ И НАСТРОЙКИ
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    BASE_DIR / "checkpoints" / "multimodal_best.pth"
)

MODEL_NAME = "distilbert-base-uncased"
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-ru-en"

IMAGE_SIZE = 224
MAX_LENGTH = 64

# Фиксированный текст для экспериментального режима
IMAGE_ONLY_TEXT = "No further information."

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

sys.path.insert(0, str(BASE_DIR))

from models.multimodal_model import MultimodalModel


# ==================================================
# НАСТРОЙКИ ИЗОБРАЖЕНИЯ
# ==================================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# ЗАГРУЗКА МОДЕЛИ
# ==================================================

@st.cache_resource
def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл модели: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = MultimodalModel(
        num_classes=2,
        pretrained=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    threshold = float(checkpoint["threshold"])

    return model, tokenizer, threshold


# ==================================================
# ЗАГРУЗКА ПЕРЕВОДЧИКА
# ==================================================

@st.cache_resource
def load_translator():

    translation_tokenizer = AutoTokenizer.from_pretrained(
        TRANSLATION_MODEL
    )

    translation_model = AutoModelForSeq2SeqLM.from_pretrained(
        TRANSLATION_MODEL
    )

    translation_model.to("cpu")
    translation_model.eval()

    return translation_tokenizer, translation_model


# ==================================================
# ПЕРЕВОД ТЕКСТА
# ==================================================

def translate_to_english(
    text,
    translation_tokenizer,
    translation_model
):

    inputs = translation_tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    with torch.no_grad():

        translated = translation_model.generate(
            **inputs,
            max_new_tokens=128
        )

    return translation_tokenizer.decode(
        translated[0],
        skip_special_tokens=True
    )


# ==================================================
# КЛАССИФИКАЦИЯ
# ==================================================

def predict(
    image,
    indication,
    model,
    tokenizer,
    threshold
):

    image = image.convert("RGB")

    image_tensor = image_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    encoding = tokenizer(
        indication,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(
                image_tensor,
                input_ids,
                attention_mask
            )

        probabilities = F.softmax(
            outputs.float(),
            dim=1
        )[0]

    normal_probability = float(
        probabilities[0].item()
    )

    abnormal_probability = float(
        probabilities[1].item()
    )

    predicted_class = (
        1 if abnormal_probability >= threshold else 0
    )

    return {
        "class": predicted_class,
        "normal_probability": normal_probability,
        "abnormal_probability": abnormal_probability,
        "threshold": threshold
    }


# ==================================================
# ИНТЕРФЕЙС
# ==================================================

st.set_page_config(
    page_title="Классификация медицинских данных",
    page_icon="🩻",
    layout="centered"
)

st.title("🩻 Классификация медицинских данных")

st.subheader(
    "Мультимодальная модель ResNet50 + DistilBERT"
)

st.write(
    "Загрузите рентгеновский снимок грудной клетки "
    "и выберите режим экспериментального анализа."
)

st.info(
    "Приложение предназначено для демонстрации "
    "исследовательской модели. Результат "
    "не является медицинским заключением."
)


# ==================================================
# ВЫБОР РЕЖИМА
# ==================================================

mode = st.radio(
    "Выберите режим классификации:",
    [
        "Мультимодальный (изображение + текст)",
        "Эксперимент: изображение с фиксированным текстом"
    ],
    index=0
)

if mode == "Мультимодальный (изображение + текст)":

    st.caption(
        "Модель использует рентгеновское изображение "
        "и введённое текстовое описание."
    )

else:

    st.info(
        "Экспериментальный режим: вместо пользовательского "
        "описания используется фиксированный нейтральный текст. "
        "Текстовая ветвь DistilBERT продолжает работать."
    )


# ==================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ==================================================

try:

    with st.spinner("Загрузка моделей..."):

        model, tokenizer, threshold = load_model()

        translation_tokenizer, translation_model = (
            load_translator()
        )

    st.success(
        f"Модели успешно загружены. Устройство: {DEVICE}"
    )

except Exception as error:

    st.error(f"Ошибка загрузки моделей: {error}")
    st.stop()


# ==================================================
# ЗАГРУЗКА ИЗОБРАЖЕНИЯ
# ==================================================

uploaded_file = st.file_uploader(
    "Загрузите рентгеновский снимок",
    type=["png", "jpg", "jpeg"]
)


# ==================================================
# ВВОД ТЕКСТА
# ==================================================

indication = ""

if mode == "Мультимодальный (изображение + текст)":

    indication = st.text_area(
        "Текстовое описание исследования",
        placeholder=(
            "Например: Боль в груди, кашель, "
            "затруднённое дыхание"
        ),
        height=120
    )

else:

    st.text_area(
        "Текстовое описание исследования",
        value=IMAGE_ONLY_TEXT,
        disabled=True,
        height=80
    )


# ==================================================
# ПРЕДВАРИТЕЛЬНЫЙ ПРОСМОТР
# ==================================================

if uploaded_file is not None:

    try:

        uploaded_image = Image.open(
            io.BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        st.image(
            uploaded_image,
            caption="Загруженное изображение",
            use_container_width=True
        )

    except Exception:

        st.error("Не удалось открыть изображение.")
        st.stop()


# ==================================================
# КЛАССИФИКАЦИЯ
# ==================================================

if st.button(
    "Выполнить классификацию",
    type="primary",
    use_container_width=True
):

    if uploaded_file is None:

        st.warning(
            "Сначала загрузите рентгеновский снимок."
        )

    elif (
        mode == "Мультимодальный (изображение + текст)"
        and not indication.strip()
    ):

        st.warning(
            "Введите текстовое описание исследования."
        )

    else:

        try:

            with st.spinner(
                "Обработка изображения и классификация..."
            ):

                uploaded_image = Image.open(
                    io.BytesIO(uploaded_file.getvalue())
                ).convert("RGB")

                # Выбираем текст в зависимости от режима
                if mode == "Мультимодальный (изображение + текст)":

                    translated_text = translate_to_english(
                        indication.strip(),
                        translation_tokenizer,
                        translation_model
                    )

                    mode_description = (
                        "Мультимодальный режим: изображение + текст"
                    )

                else:

                    translated_text = IMAGE_ONLY_TEXT

                    mode_description = (
                        "Экспериментальный режим: изображение "
                        "+ фиксированный нейтральный текст"
                    )

                # Классификация
                result = predict(
                    uploaded_image,
                    translated_text,
                    model,
                    tokenizer,
                    threshold
                )

            # ==================================================
            # РЕЗУЛЬТАТЫ
            # ==================================================

            st.divider()

            st.subheader("Режим эксперимента")
            st.write(mode_description)

            st.subheader(
                "Текст, переданный модели"
            )

            st.info(translated_text)

            st.header(
                "Результат классификации"
            )

            if result["class"] == 1:

                st.error(
                    "Предсказанный класс: ABNORMAL"
                )

            else:

                st.success(
                    "Предсказанный класс: NORMAL"
                )

            st.subheader("Вероятности классов")

            st.write(
                f"Normal: "
                f"{result['normal_probability']:.2%}"
            )

            st.progress(
                result["normal_probability"]
            )

            st.write(
                f"Abnormal: "
                f"{result['abnormal_probability']:.2%}"
            )

            st.progress(
                result["abnormal_probability"]
            )

            st.caption(
                f"Порог классификации: "
                f"{result['threshold']:.2f}"
            )

            st.warning(
                "Результат является экспериментальным "
                "предсказанием модели и не должен "
                "использоваться для постановки диагноза."
            )

        except Exception as error:

            st.error(
                f"Ошибка во время классификации: {error}"
            )


# ==================================================
# ИНФОРМАЦИЯ О ПРОЕКТЕ
# ==================================================

st.divider()

st.subheader("Информация о системе")

st.write("**Архитектура:** ResNet50 + DistilBERT")
st.write("**Язык ввода:** русский")
st.write("**Перевод:** Helsinki-NLP OPUS-MT")
st.write("**Классы:** Normal / Abnormal")

st.caption(
    "Учебный проект по мультимодальному глубокому обучению."
)

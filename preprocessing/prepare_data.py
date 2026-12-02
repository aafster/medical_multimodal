
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

# ============================================================
# НАСТРОЙКИ ПРОЕКТА
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = BASE_DIR / "data" / "reports" / "ecgen-radiology"
IMAGES_DIR = BASE_DIR / "data" / "images"

OUTPUT_FILE = BASE_DIR / "data" / "metadata.csv"

# ============================================================
# ИЗВЛЕЧЕНИЕ ДАННЫХ ИЗ XML
# ============================================================

def extract_report(xml_path):
    try:
        root = ET.parse(xml_path).getroot()

        # В XML идентификатор хранится в атрибуте id
        report_element = root.find("IUXRId")

        report_id = (
            report_element.get("id", "")
            if report_element is not None
            else ""
        )

        # Извлекаем текстовые поля
        abstract = root.find(".//Abstract")
        fields = {}

        if abstract is not None:
            for item in abstract.findall("AbstractText"):
                label = item.attrib.get("Label", "")
                text = "".join(item.itertext()).strip()
                fields[label] = text

        # Извлекаем диагностическую категорию
        major_element = root.find(".//MeSH/major")

        major = (
            "".join(major_element.itertext()).strip()
            if major_element is not None
            else ""
        )

        # Извлекаем идентификаторы изображений
        images = []

        for image in root.findall(".//parentImage"):
            image_id = image.attrib.get("id", "")

            if image_id:
                images.append(image_id + ".png")

        return {
            "report_id": report_id,
            "findings": fields.get("FINDINGS", ""),
            "impression": fields.get("IMPRESSION", ""),
            "indication": fields.get("INDICATION", ""),
            "major": major,
            "images": images
        }

    except ET.ParseError as error:
        print(f"Ошибка XML {xml_path}: {error}")
        return None

    except Exception as error:
        print(f"Ошибка обработки {xml_path}: {error}")
        return None


# ============================================================
# ПОИСК ИЗОБРАЖЕНИЙ
# ============================================================

def build_image_index():
    image_index = {}

    for image_path in IMAGES_DIR.rglob("*.png"):
        image_index[image_path.name] = image_path

    print(f"Найдено PNG-изображений: {len(image_index)}")

    return image_index


# ============================================================
# ОПРЕДЕЛЕНИЕ КЛАССА
# ============================================================

def get_binary_label(major):
    major = major.strip().lower()

    if not major:
        return None

    if major == "no indexing":
        return None

    if major == "normal":
        return 0

    return 1


# ============================================================
# ОСНОВНАЯ ПОДГОТОВКА ДАННЫХ
# ============================================================

def main():

    print("=" * 60)
    print("ПОДГОТОВКА МУЛЬТИМОДАЛЬНОГО МЕДИЦИНСКОГО ДАТАСЕТА")
    print("=" * 60)

    if not REPORTS_DIR.exists():
        raise FileNotFoundError(
            f"Папка отчётов не найдена: {REPORTS_DIR}"
        )

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Папка изображений не найдена: {IMAGES_DIR}"
        )

    image_index = build_image_index()

    xml_files = sorted(REPORTS_DIR.rglob("*.xml"))

    print(f"Найдено XML-отчётов: {len(xml_files)}")

    records = []

    missing_images = 0
    skipped_labels = 0
    processed_reports = 0

    for index, xml_path in enumerate(xml_files):

        report = extract_report(xml_path)

        if report is None:
            continue

        processed_reports += 1

        label = get_binary_label(report["major"])

        if label is None:
            skipped_labels += 1
            continue

        for image_name in report["images"]:

            image_path = image_index.get(image_name)

            if image_path is None:
                missing_images += 1
                continue

            records.append({
                "report_id": report["report_id"],
                "study_id": report["report_id"],
                "image_path": str(image_path.relative_to(BASE_DIR)),
                "findings": report["findings"],
                "impression": report["impression"],
                "indication": report["indication"],
                "original_label": report["major"],
                "label": label
            })

        if (index + 1) % 500 == 0:
            print(
                f"Обработано отчётов: {index + 1}/{len(xml_files)}"
            )

    # ========================================================
    # СОХРАНЕНИЕ РЕЗУЛЬТАТА
    # ========================================================

    df = pd.DataFrame(records)

    if df.empty:
        print("ОШИБКА: не удалось сформировать датасет!")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ПОДГОТОВКА ЗАВЕРШЕНА")
    print("=" * 60)

    print(f"Обработано отчётов: {processed_reports}")
    print(f"Найдено пар изображение-отчёт: {len(df)}")
    print(f"Пропущено изображений: {missing_images}")
    print(f"Пропущено неопределённых меток: {skipped_labels}")

    print(f"\nРазмер итогового датасета: {df.shape}")

    print("\nРаспределение классов:")

    print(
        df["label"]
        .map({0: "normal", 1: "abnormal"})
        .value_counts()
    )

    print("\nКоличество уникальных исследований:")
    print(df["study_id"].nunique())

    print(f"\nФайл сохранён: {OUTPUT_FILE}")

    print("\nПервые пять записей:")
    print(df.head().to_string())


if __name__ == "__main__":
    main()

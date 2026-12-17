import csv
import io
import json
import random
import re
from pathlib import Path
from collections import defaultdict
from urllib.request import urlopen

from datasets import load_dataset, Image as HFImage
from PIL import Image
from tqdm import tqdm


DATASET = "nikhilny25/ff-images-dataset"
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "ffpp_v1"

SEED = 42

FAKE_METHODS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

TARGETS = {
    "train": 8000,
    "validation": 1000,
    "test": 1000,
}

SPLIT_URL = (
    "https://raw.githubusercontent.com/"
    "ondyari/FaceForensics/master/dataset/splits/"
)


def load_official_splits():
    mapping = {}

    files = {
        "train": "train.json",
        "validation": "val.json",
        "test": "test.json",
    }

    for split, filename in files.items():
        with urlopen(
            SPLIT_URL + filename,
            timeout=30
        ) as response:
            pairs = json.load(response)

        for pair in pairs:
            for video_id in pair:
                video_id = str(video_id).zfill(3)

                if (
                    video_id in mapping
                    and mapping[video_id] != split
                ):
                    raise RuntimeError(
                        "Kaynak video çakışması."
                    )

                mapping[video_id] = split

    return mapping


def get_source_ids(category, video_id):
    if category == "original":
        if re.fullmatch(r"\d{3}", video_id):
            return [video_id]

    elif category in FAKE_METHODS:
        if re.fullmatch(r"\d{3}_\d{3}", video_id):
            return video_id.split("_")

    return []


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Veri klasörü zaten mevcut: {OUTPUT}"
        )

    rng = random.Random(SEED)

    print("Resmi FaceForensics++ ayrımları alınıyor...")
    official_splits = load_official_splits()

    print("Önbellekteki veri seti yükleniyor...")
    raw = load_dataset(DATASET)

    buckets = defaultdict(list)
    seen = set()

    print("Kaynak video kimlikleri kontrol ediliyor...")

    for original_split, data in raw.items():
        meta = data.select_columns([
            "category",
            "video_id",
            "frame_number",
        ])

        for index, row in enumerate(tqdm(meta)):
            category = row["category"]
            video_id = str(row["video_id"])
            frame = int(row["frame_number"])

            ids = get_source_ids(category, video_id)

            if not ids:
                continue

            assigned = {
                official_splits.get(x)
                for x in ids
            }

            if None in assigned or len(assigned) != 1:
                continue

            split = assigned.pop()

            key = (category, video_id, frame)

            if key in seen:
                continue

            seen.add(key)

            buckets[(split, category)].append({
                "original_split": original_split,
                "index": index,
                "video_id": video_id,
                "frame": frame,
                "category": category,
                "split": split,
                "source_ids": ids,
            })

    selected = []

    print("\nKullanılabilir veri dağılımı:")

    for split, target in TARGETS.items():
        for category in ["original"] + FAKE_METHODS:
            group = buckets[(split, category)]

            count = (
                target if category == "original"
                else target // len(FAKE_METHODS)
            )

            print(
                f"{split:12} {category:18} "
                f"Mevcut: {len(group):6} "
                f"Seçilecek: {count}"
            )

            if len(group) < count:
                raise RuntimeError(
                    f"Yetersiz veri: {split}/{category}"
                )

            selected.extend(rng.sample(group, count))

    # Kaynak video sızıntısını kontrol et.
    split_sources = defaultdict(set)

    for item in selected:
        split_sources[item["split"]].update(
            item["source_ids"]
        )

    splits = list(TARGETS)

    for i, first in enumerate(splits):
        for second in splits[i + 1:]:
            overlap = (
                split_sources[first]
                & split_sources[second]
            )

            if overlap:
                raise RuntimeError(
                    "Eğitim-test veri sızıntısı bulundu."
                )

    print("\nKaynak video çakışması bulunmadı.")

    # Görüntüleri tekrar sıkıştırmadan al.
    encoded = {
        name: data.cast_column(
            "image", HFImage(decode=False)
        )
        for name, data in raw.items()
    }

    OUTPUT.mkdir(parents=True)

    manifest = []

    for item in tqdm(
        selected, desc="Görüntüler kaydediliyor"
    ):
        record = encoded[
            item["original_split"]
        ][item["index"]]["image"]

        image_bytes = record.get("bytes")

        if image_bytes is None:
            image_bytes = Path(
                record["path"]
            ).read_bytes()

        with Image.open(
            io.BytesIO(image_bytes)
        ) as image:
            extension = (
                image.format or "PNG"
            ).lower()

        if extension == "jpeg":
            extension = "jpg"

        label = (
            0 if item["category"] == "original"
            else 1
        )

        class_name = "real" if label == 0 else "fake"

        relative_path = (
            Path(item["split"])
            / class_name
            / item["category"]
            / (
                f"{item['video_id']}_"
                f"{item['frame']:04d}.{extension}"
            )
        )

        path = OUTPUT / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image_bytes)

        manifest.append({
            "path": relative_path.as_posix(),
            "split": item["split"],
            "label": label,
            "category": item["category"],
            "video_id": item["video_id"],
            "frame": item["frame"],
        })

    with open(
        OUTPUT / "manifest.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(manifest[0].keys()),
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("\nVERİ HAZIRLAMA TAMAMLANDI")
    print(f"Toplam görüntü: {len(manifest)}")
    print(f"Veri klasörü: {OUTPUT}")
    print("Etiketler: 0 = Gerçek, 1 = Sahte")


if __name__ == "__main__":
    main()
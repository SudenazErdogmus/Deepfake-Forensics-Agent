import csv
import io
import random

from collections import defaultdict
from pathlib import Path

from datasets import load_dataset, Image as HFImage
from PIL import Image
from tqdm import tqdm

from prepare_dataset import (
    DATASET,
    FAKE_METHODS,
    load_official_splits,
    get_source_ids,
)


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "data" / "ffpp_sequences"

SEQUENCE_LENGTH = 16
SEED = 42

SPLITS = [
    "train",
    "validation",
    "test",
]


def select_frames(records):

    ordered = sorted(
        records,
        key=lambda item: item["frame"],
    )

    if len(ordered) < SEQUENCE_LENGTH:
        return None

    indices = [
        i * len(ordered) // SEQUENCE_LENGTH
        for i in range(SEQUENCE_LENGTH)
    ]

    return [
        ordered[index]
        for index in indices
    ]


def main():

    if OUTPUT.exists():
        raise RuntimeError(
            f"Veri klasörü zaten mevcut: {OUTPUT}"
        )

    rng = random.Random(SEED)

    print("Resmi FaceForensics++ ayrımları yükleniyor...")

    official_splits = load_official_splits()

    print("Orijinal veri seti yükleniyor...")

    raw = load_dataset(DATASET)

    groups = defaultdict(list)
    seen = set()

    print("Video kareleri gruplandırılıyor...")

    for original_split, dataset in raw.items():

        metadata = dataset.select_columns([
            "category",
            "video_id",
            "frame_number",
        ])

        for index, row in enumerate(tqdm(metadata)):

            category = row["category"]
            video_id = str(row["video_id"])
            frame = int(row["frame_number"])

            source_ids = get_source_ids(
                category,
                video_id,
            )

            if not source_ids:
                continue

            assigned = {
                official_splits.get(source_id)
                for source_id in source_ids
            }

            if (
                None in assigned
                or len(assigned) != 1
            ):
                continue

            split = assigned.pop()

            key = (
                category,
                video_id,
                frame,
            )

            if key in seen:
                continue

            seen.add(key)

            groups[
                (split, category, video_id)
            ].append({

                "split": split,

                "category": category,

                "video_id": video_id,

                "frame": frame,

                "source_ids": source_ids,

                "original_split": original_split,

                "index": index,
            })

    buckets = defaultdict(list)

    for key, records in groups.items():

        split, category, video_id = key

        sequence = select_frames(records)

        if sequence is None:
            continue

        buckets[(split, category)].append({

            "video_id": video_id,

            "category": category,

            "split": split,

            "frames": sequence,
        })

    selected = []

    print("\nDengeli video dağılımı:")

    for split in SPLITS:

        real_count = len(
            buckets[(split, "original")]
        )

        fake_min = min(
            len(buckets[(split, category)])
            for category in FAKE_METHODS
        )

        target = min(
            real_count,
            fake_min * len(FAKE_METHODS),
        )

        target -= target % len(FAKE_METHODS)

        if target == 0:
            raise RuntimeError(
                f"Yetersiz video: {split}"
            )

        for category in ["original"] + FAKE_METHODS:

            candidates = sorted(
                buckets[(split, category)],
                key=lambda item: item["video_id"],
            )

            count = (
                target
                if category == "original"
                else target // len(FAKE_METHODS)
            )

            chosen = rng.sample(
                candidates,
                count,
            )

            selected.extend(chosen)

            print(
                f"{split:12} "
                f"{category:18} "
                f"Video: {count:4} "
                f"Kare: {count * SEQUENCE_LENGTH:6}"
            )

    # Kaynak video çakışması kontrolü

    split_sources = defaultdict(set)

    for sequence in selected:

        split = sequence["split"]

        for record in sequence["frames"]:

            split_sources[split].update(
                record["source_ids"]
            )

    for i, first in enumerate(SPLITS):

        for second in SPLITS[i + 1:]:

            overlap = (
                split_sources[first]
                & split_sources[second]
            )

            if overlap:
                raise RuntimeError(
                    f"Kaynak video çakışması: "
                    f"{first} / {second}"
                )

    print("\nKaynak video çakışması bulunmadı.")

    encoded = {

        name: dataset.cast_column(
            "image",
            HFImage(decode=False),
        )

        for name, dataset in raw.items()
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest = []

    print("\nSıralı görüntüler kaydediliyor...")

    for sequence in tqdm(selected):

        split = sequence["split"]
        category = sequence["category"]
        video_id = sequence["video_id"]

        label = (
            0
            if category == "original"
            else 1
        )

        class_name = (
            "real"
            if label == 0
            else "fake"
        )

        sequence_id = (
            f"{category}/{video_id}"
        )

        for position, item in enumerate(
            sequence["frames"]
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

            relative_path = (

                Path(split)

                / class_name

                / category

                / video_id

                / (
                    f"{position:02d}_"
                    f"{item['frame']:06d}."
                    f"{extension}"
                )
            )

            path = OUTPUT / relative_path

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            path.write_bytes(image_bytes)

            manifest.append({

                "path": relative_path.as_posix(),

                "split": split,

                "label": label,

                "category": category,

                "video_id": video_id,

                "sequence_id": sequence_id,

                "position": position,

                "frame_number": item["frame"],

                "source_ids": ",".join(
                    item["source_ids"]
                ),
            })

    with open(

        OUTPUT / "manifest.csv",

        "w",

        newline="",

        encoding="utf-8",

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(
                manifest[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("\n" + "=" * 50)

    print("VIDEO VERİ HAZIRLAMA TAMAMLANDI")

    print(f"Toplam video: {len(selected)}")

    print(f"Video başına kare: {SEQUENCE_LENGTH}")

    print(f"Toplam görüntü: {len(manifest)}")

    print(f"Veri klasörü: {OUTPUT}")

    print("Etiketler: 0 = Gerçek, 1 = Sahte")

    print("=" * 50)


if __name__ == "__main__":
    main()
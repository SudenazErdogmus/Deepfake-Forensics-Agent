from collections import Counter, defaultdict
from datasets import load_dataset

DATASET_NAME = "nikhilny25/ff-images-dataset"

print("Veri seti indiriliyor...")
dataset = load_dataset(DATASET_NAME)

for split, data in dataset.items():
    print(f"\n{'=' * 50}")
    print(f"SPLIT: {split}")
    print(f"Görüntü sayısı: {len(data)}")

    metadata = data.select_columns([
        "label",
        "category",
        "video_id",
    ])

    print("Sınıf dağılımı:")
    print(Counter(metadata["label"]))

    print("Kategori dağılımı:")
    print(Counter(metadata["category"]))

    examples = defaultdict(set)

    for row in metadata:
        category = row["category"]

        if len(examples[category]) < 5:
            examples[category].add(row["video_id"])

    print("\nÖrnek video kimlikleri:")

    for category, ids in examples.items():
        print(category, sorted(ids))

    print("\nGörüntü boyutu:", data[0]["image"].size)

print("\nVERİ SETİ KONTROLÜ TAMAMLANDI.")
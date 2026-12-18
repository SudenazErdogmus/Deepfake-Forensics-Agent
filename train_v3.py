import argparse
import hashlib
import json
import random
import time

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from PIL import Image

from torch.utils.data import (
    Dataset,
    ConcatDataset,
    DataLoader,
)

from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from tqdm.auto import tqdm

from models_v2 import build_v2_model

from train_v2 import RandomCodecAugmentation

from train import atomic_save


# ==================================================
# CONFIG
# ==================================================

FRAME_COUNT = 16

IMAGE_SIZE = 224

MODEL_NAME = "rgb_v2"

CLASS_MAPPING = {
    "real": 0,
    "fake": 1,
}


def seed_everything(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ==================================================
# NOISE AUGMENTATION
# ==================================================

class RandomGaussianNoise:

    def __init__(self, probability=0.25):

        self.probability = probability

    def __call__(self, tensor):

        if random.random() >= self.probability:

            return tensor

        std = random.uniform(
            0.005,
            0.03,
        )

        noise = torch.randn_like(
            tensor
        ) * std

        return (
            tensor + noise
        ).clamp(0, 1)


def build_transform(training):

    operations = [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
    ]

    if training:

        operations.extend([

            transforms.RandomHorizontalFlip(
                0.5
            ),

            RandomCodecAugmentation(),

            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.10,
                        contrast=0.10,
                    ),
                ],
                p=0.20,
            ),
        ])

    operations.append(
        transforms.ToTensor()
    )

    if training:

        operations.append(
            RandomGaussianNoise()
        )

    return transforms.Compose(
        operations
    )


# ==================================================
# CLIP DATASET
# ==================================================

class ClipDataset(Dataset):

    def __init__(
        self,
        clips,
        sources,
        training,
    ):

        if not clips:

            raise ValueError(
                "Veri seti bos."
            )

        self.clips = clips

        self.sources = set(sources)

        self.transform = build_transform(
            training
        )

        self.labels = np.repeat(

            np.array([
                clip["label"]
                for clip in clips
            ], dtype=np.int64),

            FRAME_COUNT,
        )

    def __len__(self):

        return len(self.clips) * FRAME_COUNT

    def __getitem__(self, index):

        clip_index = index // FRAME_COUNT

        frame_index = index % FRAME_COUNT

        clip = self.clips[clip_index]

        if clip["kind"] == "npy":

            array = np.load(
                clip["path"],
                mmap_mode="r",
                allow_pickle=False,
            )

            frame = np.array(
                array[frame_index],
                copy=True,
            )

            image = Image.fromarray(
                frame
            ).convert("RGB")

        else:

            with Image.open(
                clip["paths"][frame_index]
            ) as source:

                image = source.convert(
                    "RGB"
                )

        return (
            self.transform(image),
            int(clip["label"]),
        )


# ==================================================
# MODERN SYNTHFORENSICS
# ==================================================

def load_modern_dataset(root, split):

    root = Path(root)

    manifest = pd.read_csv(
        root / "prepared_manifest.csv",
        dtype={"source_id": str},
    )

    # Test verileri egitime alinmaz.
    # Unseen generator subset de egitime alinmaz.

    manifest = manifest[
        (manifest["split"] == split)
        & (manifest["subset"] == "known")
        & (manifest["status"] == "ok")
    ].copy()

    if manifest["source_id"].duplicated().any():

        raise RuntimeError(
            "Tekrar eden modern kaynak bulundu."
        )

    clips = []

    sources = set()

    for _, row in manifest.iterrows():

        sources.add(
            str(row["source_id"]).zfill(3)
        )

        for label, column in [
            (0, "real_path"),
            (1, "fake_path"),
        ]:

            path = (
                root
                / "prepared_sequences"
                / row[column]
            )

            if not path.is_file():

                raise FileNotFoundError(
                    path
                )

            array = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

            if array.shape != (
                FRAME_COUNT,
                IMAGE_SIZE,
                IMAGE_SIZE,
                3,
            ):

                raise ValueError(
                    f"Gecersiz dizi: {path}"
                )

            if array.dtype != np.uint8:

                raise ValueError(
                    f"Gecersiz dtype: {path}"
                )

            clips.append({
                "kind": "npy",
                "path": path,
                "label": label,
            })

    return ClipDataset(
        clips=clips,
        sources=sources,
        training=(split == "train"),
    )


# ==================================================
# LEGACY FACEFORENSICS++
# ==================================================

def load_legacy_dataset(root, split):

    root = Path(root)

    manifest = pd.read_csv(
        root / "manifest.csv",
        dtype={"video_id": str},
    )

    manifest = manifest[
        manifest["split"] == split
    ].copy()

    order_column = (

        "position"

        if "position" in manifest.columns

        else "frame_number"
    )

    manifest[order_column] = pd.to_numeric(
        manifest[order_column]
    )

    clips = []

    sources = set()

    groups = manifest.groupby([
        "category",
        "video_id",
    ])

    for (
        category,
        video_id,
    ), group in groups:

        group = group.sort_values(
            order_column
        )

        assert len(group) == FRAME_COUNT

        assert group["label"].nunique() == 1

        label = int(
            group["label"].iloc[0]
        )

        assert label in [0, 1]

        paths = [

            root / relative_path

            for relative_path
            in group["path"]
        ]

        if not all(
            path.is_file()
            for path in paths
        ):

            raise RuntimeError(
                "Eksik FF++ karesi bulundu."
            )

        source_ids = str(
            video_id
        ).split("_")

        sources.update([
            source_id.zfill(3)
            for source_id in source_ids
        ])

        clips.append({
            "kind": "image",
            "paths": paths,
            "label": label,
        })

    return ClipDataset(
        clips=clips,
        sources=sources,
        training=(split == "train"),
    )


# ==================================================
# BALANCED BATCH SAMPLING
# ==================================================

def draw_indices(rng, pool, count):

    if len(pool) == 0:

        raise RuntimeError(
            "Bos sinif havuzu."
        )

    selected = []

    remaining = count

    while remaining > 0:

        shuffled = rng.permutation(
            pool
        )

        take = min(
            remaining,
            len(shuffled),
        )

        selected.extend(
            shuffled[:take].tolist()
        )

        remaining -= take

    return np.asarray(
        selected,
        dtype=np.int64,
    )


def build_batches(
    modern,
    legacy,
    variant,
    batch_size,
    steps,
    seed,
):

    rng = np.random.default_rng(
        seed
    )

    if batch_size % 4 != 0:

        raise ValueError(
            "Batch size 4'un kati olmali."
        )

    if variant == "modern":

        domains = [
            (modern, 0, batch_size),
        ]

    elif variant == "replay":

        domains = [

            (
                modern,
                0,
                batch_size // 2,
            ),

            (
                legacy,
                len(modern),
                batch_size // 2,
            ),
        ]

    else:

        raise ValueError(variant)

    parts = []

    for dataset, offset, quota in domains:

        per_class = quota // 2

        for label in [0, 1]:

            pool = (

                np.flatnonzero(
                    dataset.labels == label
                )

                + offset
            )

            selected = draw_indices(

                rng,

                pool,

                steps * per_class,
            )

            parts.append(
                selected.reshape(
                    steps,
                    per_class,
                )
            )

    batches = np.concatenate(
        parts,
        axis=1,
    )

    for row in batches:

        rng.shuffle(row)

    return batches.tolist()


# ==================================================
# TRAINING
# ==================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
):

    model.train()

    amp = device.type == "cuda"

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    for images, labels in tqdm(
        loader,
        desc="Training",
        leave=False,
    ):

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type=device.type,
            enabled=amp,
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels,
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        count = labels.size(0)

        total_loss += loss.item() * count

        total_correct += int(

            (
                logits.argmax(dim=1)
                == labels
            ).sum().item()
        )

        total_samples += count

    return {
        "loss": (
            total_loss / total_samples
        ),

        "accuracy": (
            total_correct / total_samples
        ),

        "samples": total_samples,
    }


# ==================================================
# VIDEO LEVEL VALIDATION
# ==================================================

def validate_video(
    model,
    loader,
    device,
):

    model.eval()

    scores = []

    labels = []

    amp = device.type == "cuda"

    with torch.inference_mode():

        for x, y in loader:

            x = x.to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=device.type,
                enabled=amp,
            ):

                logits = model(x)

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )[:, 1]

            scores.extend(
                probabilities.cpu().tolist()
            )

            labels.extend(
                y.tolist()
            )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    ).reshape(-1, FRAME_COUNT)

    labels = np.asarray(
        labels,
        dtype=np.int64,
    ).reshape(-1, FRAME_COUNT)

    assert np.all(
        labels == labels[:, :1]
    )

    video_scores = scores.mean(
        axis=1
    )

    video_labels = labels[:, 0]

    predictions = (
        video_scores >= 0.5
    ).astype(int)

    return {

        "videos": len(video_labels),

        "accuracy": float(
            accuracy_score(
                video_labels,
                predictions,
            )
        ),

        "auroc": float(
            roc_auc_score(
                video_labels,
                video_scores,
            )
        ),

        "f1": float(
            f1_score(
                video_labels,
                predictions,
                zero_division=0,
            )
        ),
    }


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        choices=["modern", "replay"],
        required=True,
    )

    parser.add_argument(
        "--modern-root",
        required=True,
    )

    parser.add_argument(
        "--legacy-root",
        required=True,
    )

    parser.add_argument(
        "--init",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device(
        args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA bulunamadi."
        )

    amp = device.type == "cuda"

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_path = output / "best.pt"

    last_path = output / "last.pt"

    if last_path.exists() and not args.resume:

        raise RuntimeError(
            "Run zaten var. --resume kullan."
        )

    # ==============================================
    # DATASETS
    # ==============================================

    modern_train = load_modern_dataset(
        args.modern_root,
        "train",
    )

    modern_val = load_modern_dataset(
        args.modern_root,
        "validation",
    )

    legacy_train = load_legacy_dataset(
        args.legacy_root,
        "train",
    )

    legacy_val = load_legacy_dataset(
        args.legacy_root,
        "validation",
    )

    train_sources = (
        modern_train.sources
        | legacy_train.sources
    )

    val_sources = (
        modern_val.sources
        | legacy_val.sources
    )

    if train_sources & val_sources:

        raise RuntimeError(
            "Kaynak video sizintisi bulundu."
        )

    print("Kaynak video denetimi basarili.")

    print(
        "Modern train kare:",
        len(modern_train),
    )

    print(
        "Legacy train kare:",
        len(legacy_train),
    )

    if args.variant == "modern":

        training_data = modern_train

    else:

        training_data = ConcatDataset([
            modern_train,
            legacy_train,
        ])

    loader_options = {

        "num_workers": args.workers,

        "pin_memory": amp,
    }

    modern_val_loader = DataLoader(

        modern_val,

        batch_size=args.batch_size,

        shuffle=False,

        **loader_options,
    )

    legacy_val_loader = DataLoader(

        legacy_val,

        batch_size=args.batch_size,

        shuffle=False,

        **loader_options,
    )

    # ==============================================
    # MODEL INITIALIZATION
    # ==============================================

    initialization = torch.load(

        args.init,

        map_location="cpu",

        weights_only=True,
    )

    assert initialization["model"] == MODEL_NAME

    assert (
        initialization["class_mapping"]
        == CLASS_MAPPING
    )

    model = build_v2_model(

        MODEL_NAME,

        pretrained=False,
    )

    model.load_state_dict(
        initialization["model_state"]
    )

    model = model.to(device)

    print(
        "Baslangic modeli yuklendi:",
        args.init,
    )

    backbone = list(
        model.backbone.parameters()
    )

    backbone_ids = {
        id(parameter)
        for parameter in backbone
    }

    head = [

        parameter

        for parameter in model.parameters()

        if id(parameter) not in backbone_ids
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone,
                "lr": 5e-5,
            },

            {
                "params": head,
                "lr": 2.5e-4,
            },
        ],
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp,
    )

    config = {

        "variant": args.variant,

        "model": MODEL_NAME,

        "seed": args.seed,

        "epochs": args.epochs,

        "batch_size": args.batch_size,

        "steps_per_epoch": (
            args.steps_per_epoch
        ),

        "augmentation": (
            "codec_blur_resize_color_noise"
        ),

        "selection_metric": (
            "mean_modern_legacy_video_auroc"
        ),

        "initialization_sha256": (
            file_hash(args.init)
        ),

        "modern_manifest_sha256": (
            file_hash(
                Path(args.modern_root)
                / "prepared_manifest.csv"
            )
        ),

        "legacy_manifest_sha256": (
            file_hash(
                Path(args.legacy_root)
                / "manifest.csv"
            )
        ),
    }

    history = []

    best_score = -1.0

    first_epoch = 1

    # ==============================================
    # RESUME
    # ==============================================

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location=device,
            weights_only=True,
        )

        assert checkpoint["config"] == config

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state"]
        )

        history = checkpoint["history"]

        best_score = checkpoint[
            "best_score"
        ]

        first_epoch = (
            checkpoint["epoch"] + 1
        )

    # ==============================================
    # FIXED TRAINING BUDGET
    # ==============================================

    print("\nV3 EGITIMI BASLADI")

    print("Variant:", args.variant)

    print("Device:", device)

    for epoch in range(
        first_epoch,
        args.epochs + 1,
    ):

        start = time.perf_counter()

        seed_everything(
            args.seed + epoch
        )

        batches = build_batches(
            modern_train,
            legacy_train,
            args.variant,
            args.batch_size,
            args.steps_per_epoch,
            args.seed + epoch,
        )

        train_loader = DataLoader(

            training_data,

            batch_sampler=batches,

            **loader_options,
        )

        train_metrics = train_epoch(

            model,

            train_loader,

            optimizer,

            criterion,

            scaler,

            device,
        )

        modern_metrics = validate_video(

            model,

            modern_val_loader,

            device,
        )

        legacy_metrics = validate_video(

            model,

            legacy_val_loader,

            device,
        )

        selection_score = (

            modern_metrics["auroc"]

            + legacy_metrics["auroc"]

        ) / 2

        scheduler.step()

        history.append({

            "epoch": epoch,

            "train": train_metrics,

            "modern_validation": (
                modern_metrics
            ),

            "legacy_validation": (
                legacy_metrics
            ),

            "selection_score": (
                selection_score
            ),

            "seconds": round(
                time.perf_counter() - start,
                2,
            ),
        })

        improved = (
            selection_score > best_score
        )

        if improved:

            best_score = selection_score

        checkpoint = {

            "model": MODEL_NAME,

            "variant": args.variant,

            "model_state": model.state_dict(),

            "class_mapping": CLASS_MAPPING,

            "epoch": epoch,

            "best_score": best_score,

            "config": config,

            "history": history,
        }

        if improved:

            atomic_save(
                checkpoint,
                best_path,
            )

            print("En iyi V3 modeli kaydedildi.")

        checkpoint.update({

            "optimizer_state": (
                optimizer.state_dict()
            ),

            "scheduler_state": (
                scheduler.state_dict()
            ),

            "scaler_state": (
                scaler.state_dict()
            ),
        })

        atomic_save(
            checkpoint,
            last_path,
        )

        with open(

            output / "history.json",

            "w",

            encoding="utf-8",

        ) as file:

            json.dump(
                history,
                file,
                indent=2,
            )

        print("\n" + "=" * 50)

        print(
            f"Epoch: {epoch}/{args.epochs}"
        )

        print(
            f"Train accuracy: "
            f"{train_metrics['accuracy']:.4f}"
        )

        print(
            f"Modern video AUROC: "
            f"{modern_metrics['auroc']:.4f}"
        )

        print(
            f"Legacy video AUROC: "
            f"{legacy_metrics['auroc']:.4f}"
        )

        print(
            f"Selection score: "
            f"{selection_score:.4f}"
        )

    print("\nV3 EGITIMI TAMAMLANDI")

    print(
        "En iyi validation skoru:",
        best_score,
    )

    print("Model:", best_path)


if __name__ == "__main__":

    main()
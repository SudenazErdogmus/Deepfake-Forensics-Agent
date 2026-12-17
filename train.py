import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from tqdm import tqdm

from models import build_model


SEED = 42


class DeepfakeDataset(Dataset):
    def __init__(
        self,
        root,
        split,
        limit=None,
    ):
        self.root = Path(root)

        with open(
            self.root / "manifest.csv",
            encoding="utf-8",
        ) as file:
            self.rows = [
                row for row in csv.DictReader(file)
                if row["split"] == split
            ]

        if limit is not None:
            rng = random.Random(SEED)
            selected = []

            for label in ["0", "1"]:
                group = [
                    row for row in self.rows
                    if row["label"] == label
                ]

                selected.extend(
                    rng.sample(
                        group,
                        min(len(group), limit // 2),
                    )
                )

            self.rows = selected

        if not self.rows:
            raise RuntimeError(
                f"Veri bulunamadı: {split}"
            )

        operations = [
            transforms.Resize((224, 224)),
        ]

        if split == "train":
            operations.append(
                transforms.RandomHorizontalFlip(0.5)
            )

        operations.append(transforms.ToTensor())

        self.transform = transforms.Compose(
            operations
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(
            self.root / row["path"]
        ) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)

        return tensor, int(row["label"])


def calculate_metrics(labels, scores):
    predictions = [
        int(score >= 0.5)
        for score in scores
    ]

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "auroc": float(
            roc_auc_score(labels, scores)
        ),
    }


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    amp=False,
):
    training = optimizer is not None

    model.train(training)

    labels = []
    scores = []
    total_loss = 0.0

    description = (
        "Training" if training else "Validation"
    )

    for images, targets in tqdm(
        loader,
        desc=description,
    ):
        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=amp,
            ):
                logits = model(images)

                loss = criterion(
                    logits,
                    targets,
                )

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        probabilities = torch.softmax(
            logits.detach().float(),
            dim=1,
        )[:, 1]

        labels.extend(
            targets.cpu().tolist()
        )

        scores.extend(
            probabilities.cpu().tolist()
        )

        total_loss += (
            loss.item() * targets.size(0)
        )

    metrics = calculate_metrics(
        labels,
        scores,
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


def atomic_save(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "cnn",
            "efficientnet",
            "hybrid",
        ],
        required=True,
    )

    parser.add_argument(
        "--data",
        default="data/ffpp_v1",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if args.device == "auto":
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA bulunamadı.")

    amp = device.type == "cuda"

    if amp:
        torch.cuda.manual_seed_all(SEED)

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )
    else:
        torch.set_num_threads(4)

    print("Cihaz:", device)
    print("Model:", args.model)

    train_data = DeepfakeDataset(
        args.data,
        "train",
        args.limit,
    )

    validation_data = DeepfakeDataset(
        args.data,
        "validation",
        (
            max(2, args.limit // 2)
            if args.limit
            else None
        ),
    )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": amp,
        "persistent_workers": args.workers > 0,
    }

    train_loader = DataLoader(
        train_data,
        shuffle=True,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_data,
        shuffle=False,
        **loader_options,
    )

    run_name = args.run_name or args.model
    output = Path("runs") / run_name
    output.mkdir(parents=True, exist_ok=True)

    last_path = output / "last.pt"
    best_path = output / "best.pt"

    if last_path.exists() and not args.resume:
        raise RuntimeError(
            "Bu çalışma zaten var. "
            "--resume veya farklı --run-name kullan."
        )

    model = build_model(
        args.model,
        pretrained=not args.resume,
    ).to(device)

    if args.model == "cnn":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=3e-4,
            weight_decay=1e-4,
        )
    else:
        backbone_parameters = list(
            model.backbone.parameters()
        )

        backbone_ids = {
            id(p) for p in backbone_parameters
        }

        other_parameters = [
            p for p in model.parameters()
            if id(p) not in backbone_ids
        ]

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": backbone_parameters,
                    "lr": 1e-4,
                },
                {
                    "params": other_parameters,
                    "lr": 5e-4,
                },
            ],
            weight_decay=1e-4,
        )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp,
    )

    best_auroc = -1.0
    start_epoch = 1
    history = []

    if args.resume:
        checkpoint = torch.load(
            last_path,
            map_location=device,
            weights_only=True,
        )

        if checkpoint["model"] != args.model:
            raise RuntimeError(
                "Checkpoint modeli uyuşmuyor."
            )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_auroc = checkpoint["best_auroc"]
        history = checkpoint["history"]

    print("Eğitim örnekleri:", len(train_data))
    print("Doğrulama örnekleri:", len(validation_data))

    with open(
        output / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            vars(args),
            file,
            indent=2,
            ensure_ascii=False,
        )

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):
        start = time.perf_counter()

        print(f"\nEpoch {epoch}/{args.epochs}")

        training = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler,
            amp,
        )

        validation = run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            amp=amp,
        )

        duration = time.perf_counter() - start

        history.append({
            "epoch": epoch,
            "train": training,
            "validation": validation,
            "seconds": duration,
        })

        improved = (
            validation["auroc"] > best_auroc
        )

        if improved:
            best_auroc = validation["auroc"]

        checkpoint = {
            "model": args.model,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_auroc": best_auroc,
            "history": history,
            "class_mapping": {
                "real": 0,
                "fake": 1,
            },
            "image_size": 224,
        }

        atomic_save(checkpoint, last_path)

        if improved:
            atomic_save(checkpoint, best_path)
            print("En iyi model kaydedildi.")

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

        print(
            f"Train accuracy: "
            f"{training['accuracy']:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{validation['accuracy']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{validation['f1']:.4f}"
        )

        print(
            f"Validation AUROC: "
            f"{validation['auroc']:.4f}"
        )

        print(
            f"Epoch süresi: {duration:.2f} sn"
        )

    print("\nEĞİTİM TAMAMLANDI")
    print("En iyi validation AUROC:", best_auroc)
    print("Model:", best_path)


if __name__ == "__main__":
    main()
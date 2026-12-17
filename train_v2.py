import argparse
import io
import json
import random
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageFilter

from torch.utils.data import DataLoader
from torchvision import transforms

from train import (
    DeepfakeDataset,
    run_epoch,
    atomic_save,
)

from models_v2 import (
    build_v2_model,
    V2_MODELS,
)


SEED = 42


# ==================================================
# ROBUST IMAGE AUGMENTATION
# ==================================================

class RandomCodecAugmentation:

    def __call__(self, image):

        image = image.convert("RGB")

        # Çözünürlük düşürme

        if random.random() < 0.25:

            width, height = image.size

            scale = random.uniform(
                0.55,
                0.95,
            )

            small = image.resize(

                (
                    max(1, int(width * scale)),
                    max(1, int(height * scale)),
                ),

                Image.Resampling.BILINEAR,
            )

            image = small.resize(

                (width, height),

                Image.Resampling.BILINEAR,
            )

        # Gaussian blur

        if random.random() < 0.20:

            image = image.filter(

                ImageFilter.GaussianBlur(

                    radius=random.uniform(
                        0.2,
                        1.2,
                    )
                )
            )

        # JPEG sıkıştırması

        if random.random() < 0.45:

            buffer = io.BytesIO()

            quality = random.randint(
                45,
                100,
            )

            image.save(

                buffer,

                format="JPEG",

                quality=quality,
            )

            buffer.seek(0)

            with Image.open(buffer) as compressed:

                image = compressed.convert(
                    "RGB"
                )

        return image


# ==================================================
# DATASET
# ==================================================

class DeepfakeDatasetV2(DeepfakeDataset):

    def __init__(

        self,

        root,

        split,

        limit=None,

        augmentation="robust",

    ):

        super().__init__(
            root,
            split,
            limit,
        )

        operations = [

            transforms.Resize(
                (224, 224)
            ),
        ]

        if split == "train":

            operations.append(

                transforms.RandomHorizontalFlip(
                    0.5
                )
            )

            if augmentation == "robust":

                operations.append(
                    RandomCodecAugmentation()
                )

                operations.append(

                    transforms.RandomApply(

                        [
                            transforms.ColorJitter(

                                brightness=0.10,

                                contrast=0.10,
                            )
                        ],

                        p=0.20,
                    )
                )

        operations.append(
            transforms.ToTensor()
        )

        self.transform = transforms.Compose(
            operations
        )


# ==================================================
# TRAINING
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--model",

        choices=V2_MODELS,

        required=True,
    )

    parser.add_argument(

        "--data",

        default="data/ffpp_v1",
    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=20,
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

        choices=[
            "auto",
            "cuda",
            "cpu",
        ],

        default="auto",
    )

    parser.add_argument(

        "--augmentation",

        choices=[
            "none",
            "robust",
        ],

        default="robust",
    )

    parser.add_argument(

        "--patience",

        type=int,

        default=5,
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

        raise RuntimeError(
            "CUDA bulunamadı."
        )

    amp = device.type == "cuda"

    if amp:

        torch.cuda.manual_seed_all(SEED)

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    else:

        torch.set_num_threads(4)

    print("Model:", args.model)

    print("Cihaz:", device)

    print(
        "Augmentation:",
        args.augmentation,
    )

    # Veri kümeleri

    train_data = DeepfakeDatasetV2(

        args.data,

        "train",

        limit=args.limit,

        augmentation=args.augmentation,
    )

    validation_data = DeepfakeDatasetV2(

        args.data,

        "validation",

        limit=(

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

    print(
        "Eğitim örnekleri:",
        len(train_data),
    )

    print(
        "Doğrulama örnekleri:",
        len(validation_data),
    )

    # Çıktı klasörü

    run_name = (

        args.run_name

        or f"{args.model}_{args.augmentation}"
    )

    output = Path("runs_v2") / run_name

    output.mkdir(

        parents=True,

        exist_ok=True,
    )

    best_path = output / "best.pt"

    last_path = output / "last.pt"

    if last_path.exists() and not args.resume:

        raise RuntimeError(

            "Bu çalışma zaten mevcut. "

            "Farklı --run-name veya --resume kullan."
        )

    # Model

    model = build_v2_model(

        args.model,

        pretrained=not args.resume,

    ).to(device)

    backbone_parameters = list(
        model.backbone.parameters()
    )

    backbone_ids = {

        id(parameter)

        for parameter in backbone_parameters
    }

    other_parameters = [

        parameter

        for parameter in model.parameters()

        if id(parameter) not in backbone_ids
    ]

    # Diferansiyel learning rate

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

    history = []

    best_auroc = -1.0

    stale_epochs = 0

    start_epoch = 1

    # Checkpoint devamı

    if args.resume:

        checkpoint = torch.load(

            last_path,

            map_location=device,

            weights_only=True,
        )

        if checkpoint["model"] != args.model:

            raise RuntimeError(
                "Model mimarisi uyuşmuyor."
            )

        if (
            checkpoint["augmentation"]
            != args.augmentation
        ):

            raise RuntimeError(
                "Augmentation ayarı uyuşmuyor."
            )

        if checkpoint["config"] != vars(args) | {"resume": False}:

            original_config = checkpoint["config"]

            current_config = vars(args).copy()

            original_config = {

                key: value

                for key, value in original_config.items()

                if key != "resume"
            }

            current_config.pop(
                "resume",
                None,
            )

            if original_config != current_config:

                raise RuntimeError(
                    "Eğitim ayarları değişti. "
                    "Yeni run-name kullan."
                )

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

        best_auroc = checkpoint["best_auroc"]

        stale_epochs = checkpoint["stale_epochs"]

        start_epoch = checkpoint["epoch"] + 1

    # Eğitim döngüsü

    print("\nV2 EĞİTİMİ BAŞLADI")

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):

        start = time.perf_counter()

        print(
            f"\nEpoch {epoch}/{args.epochs}"
        )

        train_metrics = run_epoch(

            model,

            train_loader,

            criterion,

            device,

            optimizer=optimizer,

            scaler=scaler,

            amp=amp,
        )

        validation_metrics = run_epoch(

            model,

            validation_loader,

            criterion,

            device,

            amp=amp,
        )

        learning_rates = [

            group["lr"]

            for group in optimizer.param_groups
        ]

        scheduler.step()

        elapsed = round(

            time.perf_counter() - start,

            2,
        )

        improved = (

            validation_metrics["auroc"]

            > best_auroc
        )

        if improved:

            best_auroc = (
                validation_metrics["auroc"]
            )

            stale_epochs = 0

        else:

            stale_epochs += 1

        history.append({

            "epoch": epoch,

            "train": train_metrics,

            "validation": validation_metrics,

            "seconds": elapsed,

            "learning_rates": learning_rates,
        })

        checkpoint = {

            "model": args.model,

            "model_state": model.state_dict(),

            "optimizer_state": (
                optimizer.state_dict()
            ),

            "scheduler_state": (
                scheduler.state_dict()
            ),

            "scaler_state": (
                scaler.state_dict()
            ),

            "epoch": epoch,

            "best_auroc": best_auroc,

            "stale_epochs": stale_epochs,

            "augmentation": args.augmentation,

            "config": vars(args).copy(),

            "history": history,

            "class_mapping": {

                "real": 0,

                "fake": 1,
            },
        }

        atomic_save(

            checkpoint,

            last_path,
        )

        if improved:

            atomic_save(

                checkpoint,

                best_path,
            )

            print(
                "En iyi V2 modeli kaydedildi."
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

        print(
            f"Train accuracy: "
            f"{train_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{validation_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{validation_metrics['f1']:.4f}"
        )

        print(
            f"Validation AUROC: "
            f"{validation_metrics['auroc']:.4f}"
        )

        print(
            f"Validation loss: "
            f"{validation_metrics['loss']:.4f}"
        )

        print(
            f"Epoch süresi: {elapsed} sn"
        )

        if stale_epochs >= args.patience:

            print(
                "Early stopping uygulandı."
            )

            break

    print("\n" + "=" * 50)

    print("V2 EĞİTİMİ TAMAMLANDI")

    print(
        f"En iyi validation AUROC: "
        f"{best_auroc:.6f}"
    )

    print(
        f"Model: {best_path}"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
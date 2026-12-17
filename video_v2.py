import argparse
import csv
import hashlib
import json
import random

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import (
    Dataset,
    DataLoader,
    TensorDataset,
)

from torchvision import transforms
from tqdm import tqdm

from models_v2 import build_v2_model
from train import calculate_metrics


SEED = 42
SEQUENCE_LENGTH = 16
FEATURE_DIM = 256


# ==================================================
# VIDEO DATASET
# ==================================================

class VideoSequenceDataset(Dataset):

    def __init__(self, root, split):

        self.root = Path(root)

        groups = defaultdict(list)

        with open(
            self.root / "manifest.csv",
            encoding="utf-8",
        ) as file:

            for row in csv.DictReader(file):

                if row["split"] == split:

                    groups[row["sequence_id"]].append(
                        row
                    )

        self.sequences = []

        for sequence_id, rows in sorted(groups.items()):

            rows.sort(
                key=lambda row: int(row["position"])
            )

            if len(rows) != SEQUENCE_LENGTH:

                raise RuntimeError(
                    f"Eksik video: {sequence_id}"
                )

            labels = {
                int(row["label"])
                for row in rows
            }

            if len(labels) != 1:
                raise RuntimeError(
                    "Video etiketleri uyuşmuyor."
                )

            frames = [
                int(row["frame_number"])
                for row in rows
            ]

            if any(
                a >= b
                for a, b in zip(frames, frames[1:])
            ):
                raise RuntimeError(
                    "Kare sırası hatalı."
                )

            self.sequences.append(rows)

        self.transform = transforms.Compose([

            transforms.Resize((224, 224)),

            transforms.ToTensor(),
        ])

    def __len__(self):

        return len(self.sequences)

    def __getitem__(self, index):

        rows = self.sequences[index]

        frames = []

        for row in rows:

            with Image.open(
                self.root / row["path"]
            ) as image:

                frames.append(

                    self.transform(
                        image.convert("RGB")
                    )
                )

        return (

            torch.stack(frames),

            int(rows[0]["label"]),

            rows[0]["sequence_id"],
        )


# ==================================================
# FEATURE EXTRACTION
# ==================================================

def extract_features(
    model,
    dataset,
    device,
    workers,
):

    loader = DataLoader(

        dataset,

        batch_size=4,

        shuffle=False,

        num_workers=workers,

        pin_memory=device.type == "cuda",
    )

    feature_batches = []
    score_batches = []
    label_batches = []
    video_ids = []

    model.eval()

    with torch.inference_mode():

        for clips, labels, ids in tqdm(

            loader,

            desc="Video özellikleri çıkarılıyor",

        ):

            batch_size, length, channels, height, width = (
                clips.shape
            )

            images = clips.reshape(

                batch_size * length,

                channels,

                height,

                width,

            ).to(device)

            with torch.autocast(

                device_type=device.type,

                enabled=device.type == "cuda",

            ):

                features = model.extract_features(
                    images
                )

                logits = model.classifier(
                    features
                )

            scores = torch.softmax(

                logits.float(),

                dim=1,

            )[:, 1]

            features = features.float().reshape(

                batch_size,

                length,

                FEATURE_DIM,
            )

            feature_batches.append(
                features.cpu()
            )

            score_batches.append(
                scores.reshape(
                    batch_size,
                    length,
                ).cpu()
            )

            label_batches.append(labels)

            video_ids.extend(ids)

    return {

        "features": torch.cat(feature_batches),

        "frame_scores": torch.cat(score_batches),

        "labels": torch.cat(label_batches),

        "video_ids": video_ids,
    }


# ==================================================
# MEAN FEATURE BASELINE
# ==================================================

class MeanFeatureClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.LayerNorm(FEATURE_DIM),

            nn.Linear(FEATURE_DIM, 128),

            nn.GELU(),

            nn.Dropout(0.3),

            nn.Linear(128, 2),
        )

    def forward(self, x):

        pooled = x.mean(dim=1)

        return self.classifier(pooled)


# ==================================================
# BIGRU + TEMPORAL ATTENTION
# ==================================================

class TemporalDeepfakeDetector(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_norm = nn.LayerNorm(
            FEATURE_DIM * 2
        )

        self.gru = nn.GRU(

            input_size=FEATURE_DIM * 2,

            hidden_size=128,

            num_layers=1,

            batch_first=True,

            bidirectional=True,
        )

        self.attention = nn.Sequential(

            nn.Linear(256, 128),

            nn.Tanh(),

            nn.Linear(128, 1),
        )

        self.classifier = nn.Sequential(

            nn.Dropout(0.3),

            nn.Linear(256, 2),
        )

    def forward(
        self,
        features,
        return_attention=False,
    ):

        # Ardışık karelerin fark vektörü

        differences = torch.zeros_like(
            features
        )

        differences[:, 1:] = (

            features[:, 1:]

            - features[:, :-1]
        )

        temporal_input = torch.cat(

            [
                features,
                differences,
            ],

            dim=-1,
        )

        temporal_input = self.input_norm(
            temporal_input
        )

        hidden, _ = self.gru(
            temporal_input
        )

        attention_scores = self.attention(
            hidden
        ).squeeze(-1)

        attention_weights = torch.softmax(

            attention_scores,

            dim=1,
        )

        video_features = (

            hidden

            * attention_weights.unsqueeze(-1)

        ).sum(dim=1)

        logits = self.classifier(
            video_features
        )

        if return_attention:

            return logits, attention_weights

        return logits


# ==================================================
# METRICS
# ==================================================

def predict_video_scores(
    model,
    features,
    device,
):

    model.eval()

    predictions = []

    with torch.inference_mode():

        for batch in features.split(64):

            logits = model(
                batch.to(device)
            )

            probabilities = torch.softmax(

                logits,

                dim=1,

            )[:, 1]

            predictions.extend(
                probabilities.cpu().tolist()
            )

    return predictions


# ==================================================
# TEMPORAL TRAINING
# ==================================================

def train_temporal(
    name,
    model,
    train_data,
    validation_data,
    device,
    output,
    feature_run,
    epochs,
):

    print(f"\nEğitiliyor: {name}")

    model = model.to(device)

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=5e-4,

        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(

        TensorDataset(

            train_data["features"],

            train_data["labels"],
        ),

        batch_size=32,

        shuffle=True,
    )

    best_auroc = -1.0
    stale = 0
    history = []

    checkpoint_path = (
        output / f"{name}.pt"
    )

    for epoch in range(1, epochs + 1):

        model.train()

        total_loss = 0.0

        for features, labels in loader:

            features = features.to(device)

            labels = labels.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(features)

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0,
            )

            optimizer.step()

            total_loss += (
                loss.item() * labels.size(0)
            )

        scores = predict_video_scores(

            model,

            validation_data["features"],

            device,
        )

        metrics = calculate_metrics(

            validation_data["labels"].tolist(),

            scores,
        )

        history.append({

            "epoch": epoch,

            "train_loss": (
                total_loss / len(loader.dataset)
            ),

            "validation": metrics,
        })

        print(

            f"{name} | Epoch {epoch:02d} | "

            f"Accuracy: {metrics['accuracy']:.4f} | "

            f"AUROC: {metrics['auroc']:.4f}"
        )

        if metrics["auroc"] > best_auroc:

            best_auroc = metrics["auroc"]

            stale = 0

            torch.save({

                "model_type": name,

                "model_state": model.state_dict(),

                "feature_run": feature_run,

                "feature_dim": FEATURE_DIM,

                "sequence_length": SEQUENCE_LENGTH,

                "best_epoch": epoch,

                "best_auroc": best_auroc,

                "validation": metrics,

                "class_mapping": {

                    "real": 0,

                    "fake": 1,
                },

            }, checkpoint_path)

        else:

            stale += 1

        if stale >= 7:

            print("Early stopping.")

            break

    with open(

        output / f"{name}_history.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(
            history,
            file,
            indent=2,
        )

    checkpoint = torch.load(

        checkpoint_path,

        map_location=device,

        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    return model, checkpoint["validation"]


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--data",

        default="data/ffpp_sequences",
    )

    parser.add_argument(

        "--image-checkpoint",

        required=True,
    )

    parser.add_argument(

        "--output",

        default="runs_video_v2",
    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=30,
    )

    parser.add_argument(

        "--workers",

        type=int,

        default=2,
    )

    args = parser.parse_args()

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    if device.type == "cuda":

        torch.cuda.manual_seed_all(SEED)

    else:

        torch.set_num_threads(4)

    output = Path(args.output)

    output.mkdir(

        parents=True,

        exist_ok=True,
    )

    image_path = Path(
        args.image_checkpoint
    )

    feature_run = image_path.parent.name

    fingerprint = hashlib.sha256(

        image_path.read_bytes()

        + (

            Path(args.data)

            / "manifest.csv"

        ).read_bytes()

    ).hexdigest()

    checkpoint = torch.load(

        image_path,

        map_location="cpu",

        weights_only=True,
    )

    image_model = build_v2_model(

        checkpoint["model"],

        pretrained=False,

    ).to(device)

    image_model.load_state_dict(
        checkpoint["model_state"]
    )

    image_model.eval()

    for parameter in image_model.parameters():

        parameter.requires_grad = False

    print("Cihaz:", device)

    print("Görüntü modeli:", feature_run)

    data = {}

    # Test bölümüne henüz dokunmuyoruz.

    for split in ["train", "validation"]:

        cache_path = (
            output / f"{split}_features.pt"
        )

        if cache_path.exists():

            cached = torch.load(

                cache_path,

                map_location="cpu",

                weights_only=True,
            )

            if cached.get("fingerprint") != fingerprint:

                raise RuntimeError(
                    "Özellik önbelleği uyuşmuyor."
                )

            data[split] = cached

        else:

            dataset = VideoSequenceDataset(

                args.data,

                split,
            )

            print(
                f"\n{split}: {len(dataset)} video"
            )

            extracted = extract_features(

                image_model,

                dataset,

                device,

                args.workers,
            )

            extracted["fingerprint"] = fingerprint

            torch.save(
                extracted,
                cache_path,
            )

            data[split] = extracted

        print(

            split,

            tuple(data[split]["features"].shape),
        )

    del image_model

    if device.type == "cuda":

        torch.cuda.empty_cache()

    labels = data[
        "validation"
    ]["labels"].tolist()

    frame_scores = data[
        "validation"
    ]["frame_scores"]

    results = {}

    # Baseline 1: Ortalama kare skoru

    results["frame_mean"] = calculate_metrics(

        labels,

        frame_scores.mean(dim=1).tolist(),
    )

    # Baseline 2: En yüksek üç kare skoru

    results["frame_top3"] = calculate_metrics(

        labels,

        frame_scores.topk(

            3,

            dim=1,

        ).values.mean(dim=1).tolist(),
    )

    # Baseline 3: Sırasız ortalama özellikler

    _, mean_metrics = train_temporal(

        "mean_feature",

        MeanFeatureClassifier(),

        data["train"],

        data["validation"],

        device,

        output,

        feature_run,

        args.epochs,
    )

    results["mean_feature"] = mean_metrics

    # Zamansal BiGRU modeli

    temporal_model, temporal_metrics = train_temporal(

        "bigru_attention",

        TemporalDeepfakeDetector(),

        data["train"],

        data["validation"],

        device,

        output,

        feature_run,

        args.epochs,
    )

    results["bigru_attention"] = temporal_metrics

    selected = max(

        results,

        key=lambda name: results[name]["auroc"],
    )

    # Kare sırasını karıştırarak zamansal kontrol

    shuffled_results = []

    generator = torch.Generator().manual_seed(
        SEED
    )

    features = data["validation"]["features"]

    for _ in range(5):

        shuffled = torch.stack([

            sequence[

                torch.randperm(

                    SEQUENCE_LENGTH,

                    generator=generator,
                )
            ]

            for sequence in features
        ])

        scores = predict_video_scores(

            temporal_model,

            shuffled,

            device,
        )

        metrics = calculate_metrics(

            labels,

            scores,
        )

        shuffled_results.append(
            metrics["auroc"]
        )

    report = {

        "feature_run": feature_run,

        "selected_video_method": selected,

        "validation_results": results,

        "shuffled_bigru_auroc": float(
            np.mean(shuffled_results)
        ),
    }

    with open(

        output / "video_validation.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            report,

            file,

            indent=2,
        )

    print("\n" + "=" * 60)

    print("VIDEO VALIDATION SONUÇLARI")

    for name, metrics in results.items():

        print(f"\n{name}")

        for metric, value in metrics.items():

            print(
                f"{metric}: {value:.4f}"
            )

    print(

        "\nBiGRU shuffled AUROC:",

        report["shuffled_bigru_auroc"],
    )

    print(

        "\nSeçilen video yöntemi:",

        selected,
    )

    print("Çıktılar:", output)


if __name__ == "__main__":

    main()
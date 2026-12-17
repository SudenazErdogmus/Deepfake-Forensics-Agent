import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
)

from torch.utils.data import DataLoader
from tqdm import tqdm

from models import build_model
from train import DeepfakeDataset, calculate_metrics


MODEL_NAMES = [
    "cnn",
    "efficientnet",
    "hybrid",
]

DISPLAY_NAMES = {
    "cnn": "Custom CNN",
    "efficientnet": "EfficientNet-B0",
    "hybrid": "EfficientNet + FFT",
}

COLORS = {
    "cnn": "#64748B",
    "efficientnet": "#2563EB",
    "hybrid": "#059669",
}

METHODS = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    output = Path("runs/evaluation")
    output.mkdir(parents=True, exist_ok=True)

    deployments = output / "deploy"
    deployments.mkdir(exist_ok=True)

    checkpoints = {}

    for name in MODEL_NAMES:
        path = Path("runs") / name / "best.pt"

        if not path.exists():
            raise FileNotFoundError(path)

        checkpoints[name] = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

    # Final model seçimi yalnızca validation ile yapılır.
    selected = max(
        MODEL_NAMES,
        key=lambda name: checkpoints[name]["best_auroc"],
    )

    print(
        "Validation ile seçilen model:",
        DISPLAY_NAMES[selected],
    )

    dataset = DeepfakeDataset(
        "data/ffpp_v1",
        "test",
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )

    results = {}
    all_predictions = []

    roc_figure, roc_axis = plt.subplots(
        figsize=(8, 6)
    )

    for name in MODEL_NAMES:
        checkpoint = checkpoints[name]

        model = build_model(
            name,
            pretrained=False,
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        model.to(device)
        model.eval()

        labels = []
        scores = []

        with torch.inference_mode():
            for images, targets in tqdm(
                loader,
                desc=f"Test: {name}",
            ):
                images = images.to(device)

                logits = model(images)

                probabilities = torch.softmax(
                    logits.float(),
                    dim=1,
                )[:, 1]

                scores.extend(
                    probabilities.cpu().tolist()
                )

                labels.extend(
                    targets.tolist()
                )

        labels = np.asarray(labels)
        scores = np.asarray(scores)

        predictions = (
            scores >= 0.5
        ).astype(int)

        metrics = calculate_metrics(
            labels,
            scores,
        )

        metrics["validation_auroc"] = float(
            checkpoint["best_auroc"]
        )

        metrics["best_epoch"] = int(
            checkpoint["epoch"]
        )

        metrics["specificity"] = float(
            (predictions[labels == 0] == 0).mean()
        )

        categories = np.array([
            row["category"]
            for row in dataset.rows
        ])

        metrics["method_recall"] = {}

        for method in METHODS:
            mask = categories == method

            metrics["method_recall"][method] = (
                float(predictions[mask].mean())
                if mask.any()
                else None
            )

        results[name] = metrics

        for row, label, score, pred in zip(
            dataset.rows, labels, scores, predictions
        ):
            all_predictions.append({
                "model": name,
                "path": row["path"],
                "category": row["category"],
                "video_id": row["video_id"],
                "actual": int(label),
                "predicted": int(pred),
                "fake_score": float(score),
            })

        matrix = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        )

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Gerçek", "Sahte"],
        ).plot(ax=ax, cmap="Blues")

        ax.set_title(DISPLAY_NAMES[name])
        fig.tight_layout()

        fig.savefig(
            output / f"confusion_{name}.png",
            dpi=180,
        )

        plt.close(fig)

        fpr, tpr, _ = roc_curve(
            labels,
            scores,
        )

        roc_axis.plot(
            fpr,
            tpr,
            linewidth=2,
            color=COLORS[name],
            label=(
                f"{DISPLAY_NAMES[name]} "
                f"(AUC={metrics['auroc']:.3f})"
            ),
        )

        # Yalnızca uygulamada gereken ağırlıklar.
        torch.save({
            "model": name,
            "model_state": checkpoint["model_state"],
            "class_mapping": {
                "real": 0,
                "fake": 1,
            },
            "image_size": 224,
        }, deployments / f"{name}.pt")

        print("\n", DISPLAY_NAMES[name])

        for key in [
            "accuracy", "precision",
            "recall", "f1", "auroc"
        ]:
            print(
                f"{key}: {metrics[key]:.4f}"
            )

        del model

    roc_axis.plot(
        [0, 1], [0, 1],
        "--",
        color="gray",
    )

    roc_axis.set_xlabel("False Positive Rate")
    roc_axis.set_ylabel("True Positive Rate")
    roc_axis.set_title("ROC Curve Comparison")
    roc_axis.legend()
    roc_axis.grid(alpha=0.2)

    roc_figure.tight_layout()
    roc_figure.savefig(
        output / "roc_comparison.png",
        dpi=180,
    )

    plt.close(roc_figure)

    # Ana performans karşılaştırması
    fig, ax = plt.subplots(figsize=(11, 6))

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
    ]

    x = np.arange(len(metric_names))
    width = 0.25

    for i, name in enumerate(MODEL_NAMES):
        bars = ax.bar(
            x + (i - 1) * width,
            [
                results[name][key]
                for key in metric_names
            ],
            width,
            color=COLORS[name],
            label=DISPLAY_NAMES[name],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Accuracy", "Precision", "Recall", "F1", "AUROC"]
    )

    ax.set_ylim(0, 1.10)
    ax.set_title("Independent Test Performance")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "model_comparison.png",
        dpi=180,
    )

    plt.close(fig)

    # Epoch bazlı eğitim grafikleri
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
    )

    chart_specs = [
        ("train", "accuracy", "Training Accuracy"),
        ("validation", "accuracy", "Validation Accuracy"),
        ("validation", "auroc", "Validation AUROC"),
        ("validation", "loss", "Validation Loss"),
    ]

    for ax, (split, metric, title) in zip(
        axes.flat,
        chart_specs,
    ):
        for name in MODEL_NAMES:
            history = json.loads(
                (
                    Path("runs")
                    / name
                    / "history.json"
                ).read_text()
            )

            ax.plot(
                [item["epoch"] for item in history],
                [
                    item[split][metric]
                    for item in history
                ],
                marker="o",
                color=COLORS[name],
                label=DISPLAY_NAMES[name],
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        output / "learning_curves.png",
        dpi=180,
    )

    plt.close(fig)

    # Manipülasyon yöntemine göre tespit başarısı
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(METHODS))

    for i, name in enumerate(MODEL_NAMES):
        bars = ax.bar(
            x + (i - 1) * width,
            [
                results[name]["method_recall"][method]
                for method in METHODS
            ],
            width,
            color=COLORS[name],
            label=DISPLAY_NAMES[name],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Recall")
    ax.set_title("Detection by Manipulation Method")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output / "method_comparison.png",
        dpi=180,
    )

    plt.close(fig)

    report = {
        "selected_model": selected,
        "selection_criterion": "validation_auroc",
        "test_size": len(dataset),
        "threshold": 0.5,
        "models": results,
    }

    with open(
        output / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    with open(
        output / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_predictions[0]),
        )

        writer.writeheader()
        writer.writerows(all_predictions)

    print("\nDEĞERLENDİRME TAMAMLANDI")
    print("Seçilen model:", DISPLAY_NAMES[selected])
    print("Çıktı klasörü:", output)


if __name__ == "__main__":
    main()
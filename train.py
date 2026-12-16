"""Compare a scratch CNN and an adapted, pretrained ResNet-18 on FER-2013."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights

SEED = 456
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
GRAY_MEAN = (0.449,)
GRAY_STD = (0.226,)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def find_split_dirs(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {data_dir}")
    candidates = []
    for current, dirs, _ in os.walk(data_dir):
        path = Path(current)
        if path.name.lower() == "train":
            test_dir = path.parent / "test"
            if test_dir.is_dir():
                train_classes = {p.name.lower() for p in path.iterdir() if p.is_dir()}
                test_classes = {p.name.lower() for p in test_dir.iterdir() if p.is_dir()}
                if len(train_classes.intersection(test_classes)) == 7:
                    candidates.append((len(train_classes), path, test_dir))
            # Don't descend inside an image-folder train tree.
            dirs[:] = []
    if not candidates:
        raise FileNotFoundError(
            f"Could not find matching train/ and test/ folders with seven emotion subfolders below {data_dir}. "
            "Point --data-dir to the extracted Kaggle FER2013 folder."
        )
    _, train_dir, test_dir = max(candidates, key=lambda row: row[0])
    return train_dir, test_dir


def gray_loader(path: str):
    with Image.open(path) as image:
        return image.convert("L")


class EmotionSubset(Dataset):
    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image, label = self.base.samples[self.indices[item]]
        image = self.base.loader(image)
        if self.transform:
            image = self.transform(image)
        return image, label, self.indices[item]


def select_training_indices(targets, cap, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(len(CLASS_NAMES)):
        indices = np.flatnonzero(np.asarray(targets) == label)
        rng.shuffle(indices)
        if cap > 0:
            indices = indices[:cap]
        selected.extend(indices.tolist())
    return np.asarray(selected, dtype=int)


def make_scratch_cnn(num_classes: int):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes),
    )


def make_resnet18(num_classes: int):
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    old_conv = model.conv1
    one_channel_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride, padding=old_conv.padding, bias=False)
    with torch.no_grad():
        one_channel_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
    model.conv1 = one_channel_conv
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, seen, correct = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count = labels.size(0)
            loss_sum += loss.item() * count
            seen += count
            correct += (logits.argmax(1) == labels).sum().item()
    return loss_sum / seen, correct / seen


def predict(model, loader, device):
    model.eval()
    targets, predictions, images = [], [], []
    with torch.no_grad():
        for batch_images, labels, _ in loader:
            logits = model(batch_images.to(device))
            targets.extend(labels.numpy().tolist())
            predictions.extend(logits.argmax(1).cpu().numpy().tolist())
            images.extend(batch_images.cpu())
    return np.asarray(targets), np.asarray(predictions), images


def save_confusion(y_true, y_pred, path, title):
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(9, 8))
    plot = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(plot, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted expression", ylabel="True expression", title=title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    threshold = matrix.max() * 0.55 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return matrix


def save_representative_predictions(images, y_true, y_pred, path, seed=SEED):
    """Plot one correct and one incorrect test example for each true class."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASS_NAMES), 2, figsize=(8, 17))
    fig.suptitle("Representative FER-2013 test predictions by expression", fontsize=14)
    axes[0, 0].set_title("Correct predictions")
    axes[0, 1].set_title("Incorrect predictions")

    for row, class_name in enumerate(CLASS_NAMES):
        class_id = row
        correct_ids = np.flatnonzero((y_true == class_id) & (y_pred == class_id))
        error_ids = np.flatnonzero((y_true == class_id) & (y_pred != class_id))
        selected = (
            int(rng.choice(correct_ids)) if len(correct_ids) else None,
            int(rng.choice(error_ids)) if len(error_ids) else None,
        )
        for col, idx in enumerate(selected):
            axis = axes[row, col]
            axis.axis("off")
            if idx is None:
                axis.text(0.5, 0.5, "No example available", ha="center", va="center")
                continue
            image = images[idx].squeeze(0).numpy() * GRAY_STD[0] + GRAY_MEAN[0]
            axis.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1)
            axis.set_title(
                f"Actual: {CLASS_NAMES[y_true[idx]]}\nPredicted: {CLASS_NAMES[y_pred[idx]]}",
                fontsize=8,
            )
        axes[row, 0].set_ylabel(class_name, rotation=0, labelpad=48, va="center")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Kaggle dataset extraction root")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=48)
    parser.add_argument("--max-train-per-class", type=int, default=0,
                        help="Cap Kaggle train images/class; 0 uses all")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs and batch-size must be positive; image-size must be at least 32")

    seed_everything(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_dir, test_dir = find_split_dirs(Path(args.data_dir))
    train_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ToTensor(), transforms.Normalize(GRAY_MEAN, GRAY_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(), transforms.Normalize(GRAY_MEAN, GRAY_STD),
    ])
    train_base = datasets.ImageFolder(train_dir, loader=gray_loader)
    test_base = datasets.ImageFolder(test_dir, loader=gray_loader)
    if train_base.classes != test_base.classes:
        raise ValueError(f"Train/test class folders do not match: {train_base.classes} vs {test_base.classes}")
    missing = set(CLASS_NAMES) - {name.lower() for name in train_base.classes}
    if missing:
        raise ValueError(f"Expected seven FER-2013 emotion folders; missing {sorted(missing)}")
    # Convert ImageFolder's alphabetical IDs to the standard FER-2013 class order.
    folder_to_standard = {folder_id: CLASS_NAMES.index(name.lower())
                          for folder_id, name in enumerate(train_base.classes)}
    train_targets = np.asarray([folder_to_standard[target] for _, target in train_base.samples])
    test_targets = np.asarray([folder_to_standard[target] for _, target in test_base.samples])
    selected = select_training_indices(train_targets, args.max_train_per_class, args.seed)
    selected_targets = train_targets[selected]
    train_indices, val_indices = train_test_split(
        selected, test_size=0.10, random_state=args.seed, stratify=selected_targets
    )
    # Subsets keep ImageFolder's original label IDs; map them in the wrapper dataset below.
    train_dataset = EmotionSubset(train_base, train_indices, train_tf)
    val_dataset = EmotionSubset(train_base, val_indices, eval_tf)
    test_dataset = EmotionSubset(test_base, np.arange(len(test_base)), eval_tf)

    train_counts = np.bincount(train_targets[train_indices], minlength=len(CLASS_NAMES))
    val_counts = np.bincount(train_targets[val_indices], minlength=len(CLASS_NAMES))
    test_counts = np.bincount(test_targets, minlength=len(CLASS_NAMES))
    class_count_rows = []
    for i, class_name in enumerate(CLASS_NAMES):
        class_count_rows.append({"class_name": class_name, "train": int(train_counts[i]),
                                 "validation": int(val_counts[i]), "test": int(test_counts[i]),
                                 "kaggle_train_available": int((train_targets == i).sum())})
    pd.DataFrame(class_count_rows).to_csv(output / "class_counts.csv", index=False)
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "class_name", "split"])
        for split_name, indices, base in (("train", train_indices, train_base),
                                          ("validation", val_indices, train_base),
                                          ("test", np.arange(len(test_base)), test_base)):
            for idx in indices:
                path, folder_id = base.samples[int(idx)]
                class_name = CLASS_NAMES[folder_to_standard[folder_id]]
                writer.writerow([os.path.relpath(path, args.data_dir), class_name, split_name])
    audit = {
        "source": "Kaggle FER2013 image-folder release (msambare/fer2013)",
        "train_directory": str(train_dir), "test_directory": str(test_dir),
        "class_order": CLASS_NAMES, "kaggle_train_count": len(train_base),
        "validation_count": len(val_indices), "held_out_test_count": len(test_base),
        "settings": vars(args),
    }
    (output / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # The datasets return ImageFolder labels; map them to FER's standard class order for training.
    def remap_labels(dataset):
        return LabelMappedDataset(dataset, folder_to_standard)
    train_dataset = remap_labels(train_dataset)
    val_dataset = remap_labels(val_dataset)
    test_dataset = remap_labels(test_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Dataset root: {args.data_dir}")
    print(f"Kaggle train images: {len(train_base):,} | selected train: {len(train_indices):,} | "
          f"validation: {len(val_indices):,} | held-out test: {len(test_base):,}")
    print(f"Device: {device}")
    for row in class_count_rows:
        print(f"  {row['class_name']}: train={row['train']}, val={row['validation']}, test={row['test']}")

    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers,
                      "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    class_weights = len(train_indices) / (len(CLASS_NAMES) * np.maximum(train_counts, 1))
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    results, histories = {}, {}
    for model_name in ("scratch_cnn", "resnet18_transfer"):
        print(f"\nTraining {model_name}")
        seed_everything(args.seed)
        model = (make_scratch_cnn(len(CLASS_NAMES)) if model_name == "scratch_cnn"
                 else make_resnet18(len(CLASS_NAMES))).to(device)
        learning_rate = 1e-3 if model_name == "scratch_cnn" else 1e-4
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        history = {"epoch": [], "train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
        best_loss, best_state = float("inf"), None
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
            for key, value in (("epoch", epoch), ("train_loss", train_loss), ("train_accuracy", train_acc),
                               ("val_loss", val_loss), ("val_accuracy", val_acc)):
                history[key].append(value)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            print(f"Epoch {epoch:02d}/{args.epochs}: train loss={train_loss:.4f}, acc={train_acc:.3f}; "
                  f"val loss={val_loss:.4f}, acc={val_acc:.3f} ({time.time()-started:.1f}s)")
        if best_state is not None:
            model.load_state_dict(best_state)
        pd.DataFrame(history).to_csv(output / f"{model_name}_history.csv", index=False)
        histories[model_name] = history
        y_true, y_pred, test_images = predict(model, test_loader, device)
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        report = classification_report(y_true, y_pred, labels=range(len(CLASS_NAMES)),
                                       target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        pd.DataFrame(report).transpose().to_csv(output / f"{model_name}_classification_report.csv")
        matrix = save_confusion(y_true, y_pred, output / f"{model_name}_confusion_matrix.png",
                                f"{model_name}: FER-2013 test confusion matrix")
        save_representative_predictions(
            test_images, y_true, y_pred,
            output / f"{model_name}_representative_predictions.png",
            seed=args.seed,
        )
        results[model_name] = {"test_accuracy": float(accuracy), "test_macro_f1": float(macro_f1),
                               "confusion_matrix": matrix.tolist()}
        torch.save(model.state_dict(), output / f"{model_name}_best.pt")
        print(f"Test accuracy={accuracy:.4f}; macro-F1={macro_f1:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, history in histories.items():
        axes[0].plot(history["epoch"], history["train_loss"], marker="o", label=f"{model_name} train")
        axes[0].plot(history["epoch"], history["val_loss"], marker="o", linestyle="--", label=f"{model_name} validation")
        axes[1].plot(history["epoch"], history["train_accuracy"], marker="o", label=f"{model_name} train")
        axes[1].plot(history["epoch"], history["val_accuracy"], marker="o", linestyle="--", label=f"{model_name} validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Weighted cross-entropy")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)
    (output / "results.json").write_text(json.dumps({"classes": CLASS_NAMES, "results": results}, indent=2), encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "test_accuracy", "test_macro_f1"])
        for model_name, metrics in results.items():
            writer.writerow([model_name, metrics["test_accuracy"], metrics["test_macro_f1"]])
    print(f"\nSaved results to {output.resolve()}")


class LabelMappedDataset(Dataset):
    """Remap ImageFolder's alphabetical IDs into the standard FER-2013 label order."""
    def __init__(self, wrapped, label_map):
        self.wrapped = wrapped
        self.label_map = label_map

    def __len__(self):
        return len(self.wrapped)

    def __getitem__(self, index):
        image, label, sample_index = self.wrapped[index]
        return image, self.label_map[label], sample_index


if __name__ == "__main__":
    main()

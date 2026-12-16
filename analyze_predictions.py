"""Create balanced correct/error prediction grids from saved FER-2013 models."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from torch import nn

import train as project


class MappedTestSet(Dataset):
    def __init__(self, base, label_map, transform):
        self.base = base
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.base.samples)

    def __getitem__(self, index):
        path, folder_label = self.base.samples[index]
        image = self.base.loader(path)
        return self.transform(image), self.label_map[folder_label]


def make_resnet_without_download(num_classes: int):
    """Build the same ResNet-18 layer layout without downloading ImageNet weights."""
    model = models.resnet18(weights=None)
    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
        stride=old_conv.stride, padding=old_conv.padding, bias=False,
    )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_predictions(model, loader, device):
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            all_true.extend(labels.numpy().tolist())
            all_pred.extend(logits.argmax(1).cpu().numpy().tolist())
    return np.asarray(all_true), np.asarray(all_pred)


def pick_examples(y_true, y_pred, seed):
    rng = random.Random(seed)
    selected = {}
    for class_id, class_name in enumerate(project.CLASS_NAMES):
        selected[class_name] = {}
        for kind, mask in (
            ("correct", (y_true == class_id) & (y_pred == class_id)),
            ("error", (y_true == class_id) & (y_pred != class_id)),
        ):
            choices = np.flatnonzero(mask).tolist()
            selected[class_name][kind] = rng.choice(choices) if choices else None
    return selected


def save_grid(model_name, selected, y_true, y_pred, test_base, data_root, output_dir):
    fig, axes = plt.subplots(len(project.CLASS_NAMES), 2, figsize=(8, 17))
    fig.suptitle(f"{model_name}: balanced FER-2013 test examples", fontsize=15)
    axes[0, 0].set_title("Correct predictions")
    axes[0, 1].set_title("Incorrect predictions")
    rows = []
    for row, class_name in enumerate(project.CLASS_NAMES):
        for col, kind in enumerate(("correct", "error")):
            ax = axes[row, col]
            index = selected[class_name][kind]
            ax.axis("off")
            if index is None:
                ax.text(0.5, 0.5, "No example available", ha="center", va="center")
                continue
            image_path, _ = test_base.samples[index]
            with Image.open(image_path) as opened:
                image = opened.convert("L").resize((48, 48))
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            actual = project.CLASS_NAMES[int(y_true[index])]
            predicted = project.CLASS_NAMES[int(y_pred[index])]
            ax.set_title(f"Actual: {actual}\nPredicted: {predicted}", fontsize=9)
            rows.append({
                "model": model_name,
                "example_type": kind,
                "actual": actual,
                "predicted": predicted,
                "relative_path": str(Path(image_path).resolve().relative_to(Path(data_root).resolve()))
                if Path(image_path).resolve().is_relative_to(Path(data_root).resolve())
                else str(image_path),
            })
        axes[row, 0].set_ylabel(class_name, rotation=0, labelpad=48, va="center")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_dir / f"{model_name}_balanced_examples.png", dpi=180)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Kaggle dataset extraction root")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _, test_dir = project.find_split_dirs(Path(args.data_dir))
    test_base = datasets.ImageFolder(test_dir, loader=project.gray_loader)
    folder_to_standard = {
        folder_id: project.CLASS_NAMES.index(name.lower())
        for name, folder_id in test_base.class_to_idx.items()
    }
    transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(project.GRAY_MEAN, project.GRAY_STD),
    ])
    test_dataset = MappedTestSet(test_base, folder_to_standard, transform)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    print(f"Device: {device}; test images: {len(test_dataset):,}")

    all_rows = []
    model_factories = {
        "scratch_cnn": project.make_scratch_cnn,
        "resnet18_transfer": make_resnet_without_download,
    }
    for model_name, factory in model_factories.items():
        checkpoint = output_dir / f"{model_name}_best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Saved checkpoint not found: {checkpoint}")
        model = factory(len(project.CLASS_NAMES)).to(device)
        try:
            state = torch.load(checkpoint, map_location=device, weights_only=True)
        except TypeError:  # Compatibility with older PyTorch releases.
            state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)
        y_true, y_pred = get_predictions(model, loader, device)
        selected = pick_examples(y_true, y_pred, args.seed)
        all_rows.extend(save_grid(
            model_name, selected, y_true, y_pred, test_base,
            args.data_dir, output_dir,
        ))
        print(f"Saved {model_name}_balanced_examples.png")

    csv_path = output_dir / "balanced_example_selections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["model", "example_type", "actual", "predicted", "relative_path"],
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()

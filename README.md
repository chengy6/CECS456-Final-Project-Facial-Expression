# FER-2013 Facial Expression Classification

A reproducible comparison of a CNN trained from scratch and a fine-tuned ResNet-18 on the seven FER-2013 expression labels. The Kaggle images are not included in this repository; download them using the instructions below.

## Dataset

Download and extract the [FER2013 Kaggle dataset](https://www.kaggle.com/datasets/msambare/fer2013). Do not commit the image dataset to GitHub.

The expected layout is:

```text
fer2013/
  train/
    angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
  test/
    angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
```

If Kaggle adds an outer folder after extraction, point `--data-dir` to the outer extraction folder; the script finds the matching `train` and `test` directories below it. The Kaggle `train` folder is split into training and validation data (90/10, stratified with seed 456). The Kaggle `test` folder remains held out until final evaluation. Both models use the same split.

## Setup (Windows)

Open Command Prompt in this project folder:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The reported run used Python 3.10.4 and an NVIDIA GeForce RTX 3070 with CUDA-enabled PyTorch. PyTorch and TorchVision versions depend on the installed wheel; record the versions used when reproducing the run. You can reuse a Python environment from another project if it already has these packages installed.

## Run

From the activated environment, use the path to the extracted Kaggle dataset. Replace the example path with your own. The same fixed stratified 90/10 split, seed, and settings are used for both models.

Quick pipeline check (do not use its scores as final results):

```bat
python train.py --data-dir C:\fer2013_kaggle --epochs 1 --max-train-per-class 1000 --image-size 48 --batch-size 64 --workers 0
```

Main experiment using the full train and test folders:

```bat
python train.py --data-dir C:\fer2013_kaggle --epochs 8 --max-train-per-class 0 --image-size 48 --batch-size 64 --workers 0
```

`--max-train-per-class 0` uses all available training examples per class. The script makes one fixed, stratified 90/10 training/validation split from the Kaggle `train` folder and evaluates on Kaggle `test`. Both models use the same examples and split. CUDA is used automatically only if installed PyTorch can access it; otherwise the run uses CPU.

The dataset is class-imbalanced, especially the disgust category. The script reports counts and uses class-weighted cross-entropy for both models. Training-only augmentation uses horizontal flips and small rotations/translations; validation and test images receive deterministic preprocessing.

## Reported results

The held-out Kaggle test results from the reported run are:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Scratch CNN | 0.5270 | 0.4564 |
| ResNet-18 transfer | 0.5645 | 0.5173 |

Curated aggregate metrics and plots are in [`results/`](results/). Running the training script creates a fresh `outputs/` directory with the detailed reports, confusion matrices, learning curves, split manifest, and model checkpoints. The recorded summary is evidence from the reported run; rerunning can produce small differences across hardware and software versions.

## Outputs

- `outputs/metrics.csv`: test accuracy and macro-F1 for each model.
- `outputs/class_counts.csv`: training, validation, and test counts by emotion.
- `outputs/split_manifest.csv`: filenames and split assignments.
- `outputs/results.json`: metrics, class labels, and confusion matrices.
- `outputs/*_history.csv`, `outputs/learning_curves.png`: train/validation loss and accuracy.
- `outputs/*_confusion_matrix.png`: labeled test confusion matrices.
- `outputs/*_classification_report.csv`: precision, recall, and F1 by class.
- `outputs/*_representative_predictions.png`: one correct and one incorrect test example for each expression and model.
- `outputs/dataset_audit.json`: run settings and split sizes.

## References

Goodfellow, I. J., Erhan, D., Carrier, P. L., et al. (2015). Challenges in representation learning: A report on three machine learning contests. *Neural Networks, 64*, 59–63. https://doi.org/10.1016/j.neunet.2014.09.005

msambare. (n.d.). *FER2013* [Data set]. Kaggle. https://www.kaggle.com/datasets/msambare/fer2013

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Torchvision. (n.d.). *ResNet-18* [Model documentation]. PyTorch. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

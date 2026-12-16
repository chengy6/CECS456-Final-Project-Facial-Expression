# FER-2013 Report Guide

Replace bracketed fields with the measurements and observations from your run.

## Introduction

This project classifies 48x48 grayscale face images into seven FER-2013 expression labels. It compares a CNN trained from scratch with an ImageNet-pretrained ResNet-18 adapted to the grayscale input. The aim is to compare held-out classification results and examine which expressions the models confuse.

## Dataset and class distribution

The images came from Kaggle's FER2013 image-folder release. The Kaggle training folder was divided into training and validation sets using a fixed stratified split; Kaggle's test folder was reserved for final evaluation. Include the split counts for angry, disgust, fear, happy, sad, surprise, and neutral from `outputs/class_counts.csv`. Discuss the class imbalance, particularly the smaller disgust category. Both models used identical examples and split assignments.

## Preprocessing and models

Images were converted to one-channel grayscale and resized to [resolution]. Training-only augmentation used horizontal flips and small rotations/translations. Validation and test inputs used deterministic preprocessing. Describe the custom CNN and the ResNet-18 adaptation: its first convolution was changed to accept one channel, pretrained first-layer filters were averaged across RGB channels, and the final layer was replaced with seven outputs. Record epochs, batch size, optimizer, learning rates, loss weighting, device, and software versions.

## Results

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Scratch CNN | [value] | [value] |
| Adapted ResNet-18 | [value] | [value] |

Insert both confusion matrices and the learning-curve plot. Compare overall accuracy with macro-F1; the latter gives each expression equal weight. Explain which model performed better and whether the curves show underfitting or overfitting.

## Error analysis

Use the confusion matrices and balanced prediction grids to identify commonly confused expressions. Each grid shows one correct and one incorrect example for each true expression. Discuss image-level factors such as subtle facial differences, pose, occlusion, low resolution, lighting, and annotation ambiguity. Avoid claiming that an image proves a person's internal emotional state; the model predicts the dataset's expression label.

## Limitations and conclusion

FER-2013 images are small grayscale face crops and the classes are imbalanced. The results describe performance on this dataset and do not establish reliable emotion inference in other settings. Summarize the measured model comparison and one possible improvement, such as class-balanced sampling, augmentation tuning, or additional data.

## References

Goodfellow, I. J., Erhan, D., Carrier, P. L., et al. (2013). Challenges in representation learning: A report on three machine learning contests. *Neural Information Processing*, 117–124. https://doi.org/10.1007/978-3-642-42051-1_16

Kaggle. (n.d.). *FER2013* (msambare). https://www.kaggle.com/datasets/msambare/fer2013

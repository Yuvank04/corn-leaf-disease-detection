# Corn Leaf Disease Detection Using DCGAN Augmentation and Transfer Learning

A deep-learning pipeline for classifying corn leaf diseases from images. The project combines a compact Deep Convolutional Generative Adversarial Network (DCGAN) augmentation stage with a ResNet50 transfer-learning classifier, followed by quantitative evaluation and an image-upload prediction workflow.

> This repository contains the original notebook and the reproducible project description. The dataset, trained weights, generated images, and personal credentials are intentionally not included.

## Project Overview

Corn diseases can reduce crop yield and are difficult to identify consistently from visual symptoms alone. This project investigates an image-classification workflow that detects four corn-leaf categories from the PlantVillage dataset. The notebook prepares the data, provides class-conditional DCGAN augmentation helpers for minority classes, trains a ResNet50 classifier, evaluates its predictions, and demonstrates single-image inference.

## Problem Statement

Build an image-based classifier that can distinguish common corn leaf diseases and healthy leaves while addressing class imbalance and providing measurable evaluation results.

## Objectives

- Prepare a corn-leaf image dataset for supervised classification.
- Provide a DCGAN-based method for synthesizing images for underrepresented classes.
- Use transfer learning with ResNet50 for multi-class classification.
- Evaluate the classifier with accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Support interactive prediction for a user-uploaded leaf image.
- Preserve a reproducible, interview-ready record of the experiment.

## Technologies Used

- Python
- TensorFlow and Keras
- ResNet50 pretrained on ImageNet
- NumPy, Pandas
- scikit-learn
- Pillow and OpenCV
- Matplotlib and Seaborn
- Kaggle API and Google Colab/Google Drive workflow
- Jupyter Notebook

## Dataset Information

The notebook downloads the PlantVillage dataset from Kaggle using:

`abdallahalidev/plantvillage-dataset`

It uses the `segmented` subset and selects the corn/maize classes:

- Cercospora leaf spot / Gray leaf spot
- Common rust
- Northern Leaf Blight
- Healthy

The recorded run produced 3,083 training images and 769 validation images across four classes, using an 80/20 split. The dataset is not stored in this repository because the download is large and the source dataset is distributed under the CC BY-NC-SA 4.0 license. Obtain it from the original Kaggle page and review its license and terms before use.

## Methodology

1. Install the notebook dependencies in a Colab or compatible TensorFlow environment.
2. Download and extract PlantVillage from Kaggle.
3. Copy the four corn/maize classes into a project dataset directory.
4. Randomly move 20% of each class into the validation directory.
5. Define the DCGAN generator, discriminator, losses, and class augmentation helper.
6. Load images at 224 x 224 for the classifier.
7. Train a ResNet50 classifier with an ImageNet-pretrained convolutional base.
8. Fine-tune the later ResNet50 layers with a smaller learning rate.
9. Evaluate predictions and save metrics to the configured Google Drive output directory.
10. Run the interactive upload cell for a single-image prediction.

## DCGAN Augmentation

The notebook defines a compact class-conditional-by-folder DCGAN workflow. Images from one class are resized to 64 x 64 and normalized to [-1, 1]. A generator maps 128-dimensional random noise to RGB images through dense, reshape, and transposed-convolution layers. A discriminator learns to distinguish real class images from generated images. For a minority class, `augment_minority_classes` trains a GAN for that class and generates images until a configured target count or per-class cap is reached.

The helper is configurable through parameters such as `target_count`, `epochs`, and `per_class_generate`. The notebook's saved outputs document the classifier run; they do not include a separate ablation proving the effect of synthetic images, so DCGAN impact should be measured explicitly in future experiments.

## Transfer Learning and Model

The classifier uses ResNet50 with ImageNet weights and `include_top=False`. A global average pooling layer, dropout, and a four-class softmax head are added. Training has two stages:

- Frozen-base training with Adam at a learning rate of `1e-3`.
- Fine-tuning after unfreezing the base and keeping the first 140 layers frozen, using Adam at `1e-5`.

Class weights are computed from the training labels. Model checkpointing monitors validation accuracy, and early stopping restores the best weights.

## Training and Evaluation

The notebook uses categorical labels, 224 x 224 RGB inputs, batch size 32, and five epochs for each of the frozen and fine-tuning stages in the recorded run. It reports a classification report, confusion matrix, per-class precision/recall/F1/support, and macro one-vs-rest ROC-AUC.

## Results

Recorded validation results from the notebook:

| Metric | Value |
| --- | ---: |
| Validation accuracy | 0.9714 |
| Validation loss | 0.0913 |
| Macro precision | 0.9581 |
| Macro recall | 0.9617 |
| Macro F1-score | 0.9598 |
| Weighted F1-score | 0.9715 |
| Macro ROC-AUC (one-vs-rest) | 0.9967 |

Per-class F1-scores:

| Class | F1-score |
| --- | ---: |
| Cercospora leaf spot / Gray leaf spot | 0.8942 |
| Common rust | 0.9958 |
| Northern Leaf Blight | 0.9512 |
| Healthy | 0.9978 |

These values are the outputs saved in the original notebook and should be treated as experiment-specific rather than as a guarantee of generalization to field images.

## How to Run

### Recommended: Google Colab

1. Open `Corn_Leaf_Disease_Detection_using_DCGAN.ipynb` in Google Colab.
2. Create a Kaggle API token in your Kaggle account and download `kaggle.json` locally. Never commit this file.
3. Run the installation cell.
4. Upload `kaggle.json` when prompted by the notebook, or configure Kaggle credentials through the runtime securely.
5. Run the dataset download and preparation cells.
6. Optionally call `augment_minority_classes` for the desired augmentation experiment.
7. Run dataset creation, classifier training, evaluation, and the interactive demo cells in order.
8. Review the generated metrics and model checkpoint in the configured Drive directory.

The full training workflow is computationally expensive and is best run with a GPU-enabled runtime. The notebook currently uses Colab and Drive paths such as `/content` and `/content/drive`; a local run requires adapting those paths and the Colab file-upload cells.

## Project Structure

```text
corn-leaf-disease-detection/
├── Corn_Leaf_Disease_Detection_using_DCGAN.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

Datasets, generated images, model checkpoints, exported reports, credentials, and runtime files are deliberately excluded from the repository.

## Future Improvements

- Run a controlled baseline-versus-DCGAN ablation with fixed seeds and identical training budgets.
- Add reproducible random seeds to dataset splitting, augmentation, and GAN training.
- Implement and validate the complete Grad-CAM heatmap visualization; the current demo identifies a convolutional layer but does not yet render a heatmap.
- Add automated notebook execution or smoke tests for preprocessing and inference.
- Export a lightweight inference service or command-line prediction script.
- Report confidence calibration and evaluate on field-collected images from outside PlantVillage.
- Replace legacy HDF5 checkpoint output with the native Keras format.
- Add experiment tracking for hyperparameters, hardware, run duration, and model artifacts.

## Privacy and Security Notes

Do not upload `kaggle.json`, API tokens, passwords, private Drive exports, or personal documents. The original notebook is preserved as requested and contains project attribution metadata; review or anonymize that metadata before making a public repository if necessary.

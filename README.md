# Image Classifier with a Vision Transformer (PyTorch)

A from-scratch Vision Transformer (ViT)-style image classifier built with PyTorch. It trains on any folder-based image classification dataset and saves a checkpoint for single-image predictions.

The repository intentionally does **not** include datasets, virtual environments, or generated model weights. They can be large, licensed separately, or contain credentials.

## Features

- Custom patch embedding, CLS token, positional embeddings, and Transformer encoder
- CUDA support when PyTorch detects a compatible NVIDIA GPU
- Any number of image classes (class names come from folder names)
- Dataset preparation from a Kaggle dataset URL/slug, a direct ZIP URL, or a local folder
- Automatic reproducible train/validation split for datasets that do not already have one
- Configurable training and checkpoint paths

## Quick start

Clone the repository, create an environment, and install the dependencies:

Python 3.10 or newer is required.

```powershell
git clone <your-repository-url>
cd <repository-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Prepare a dataset, train, then predict:

```powershell
python prepare_dataset.py --source <dataset-source>
python train.py
python predict.py path\to\image.jpg
```

Use `python train.py --help` or `python prepare_dataset.py --help` to view all options.

## Dataset setup

Training expects this layout:

```text
dataset/
├── train/
│   ├── class_a/
│   │   └── image1.jpg
│   └── class_b/
│       └── image2.jpg
└── val/
    ├── class_a/
    └── class_b/
```

`torchvision.datasets.ImageFolder` uses the folder names as labels. For example, `cats/` and `dogs/` produces two classes; `daisy/`, `rose/`, and `sunflower/` produces three. Both `train` and `val` must have the same class-folder names.

### Option A: Kaggle

You do not put a Kaggle API key in the repository. Instead, create a Kaggle account, open **Settings → API → Create New Token**, and configure the downloaded `kaggle.json` locally according to Kaggle's instructions. The file is ignored by Git.

Then pass either a Kaggle dataset slug or its page URL:

```powershell
# Dataset slug
python prepare_dataset.py --source owner/dataset-name

# Kaggle dataset page URL
python prepare_dataset.py --source https://www.kaggle.com/datasets/owner/dataset-name
```

The script uses locally configured Kaggle credentials via `kagglehub`; credentials are never committed or printed. A Kaggle page URL is not, by itself, sufficient for private or restricted datasets—each user must accept its rules and authenticate with their own account.

### Option B: A direct ZIP download link

For a public, direct link ending in `.zip`:

```powershell
python prepare_dataset.py --source https://example.com/my-images.zip
```

The archive may already contain `train/` and `val/` folders. Otherwise it must contain one folder per class, for example `cats/` and `dogs/`; the script creates a deterministic 80/20 train/validation split. Adjust it if needed:

```powershell
python prepare_dataset.py --source https://example.com/my-images.zip --val-fraction 0.15 --seed 7
```

### Option C: Your own local dataset

Point to a folder already on disk:

```powershell
# Copies existing train/ and val/ directories
python prepare_dataset.py --source D:\Datasets\my-classifier-data

# Or splits class folders such as D:\Datasets\flowers\daisy and ...\rose
python prepare_dataset.py --source D:\Datasets\flowers --val-fraction 0.2
```

To keep an already prepared dataset elsewhere, skip preparation and give its location to training:

```powershell
python train.py --data-dir D:\Datasets\ready-to-train
```

`prepare_dataset.py` requires an empty output directory, preventing accidental overwrites. Use `--output-dir another-folder` if `dataset/` is already populated.

## Training

The default command trains for 10 epochs, uses a batch size of 64, and writes the best validation checkpoint to `best_model.pth`:

```powershell
python train.py
```

Example with custom settings:

```powershell
python train.py --data-dir dataset --epochs 20 --batch-size 32 --learning-rate 0.0001 --output checkpoints\flowers.pth
```

PyTorch uses CUDA automatically if it is available; otherwise it runs on the CPU. On Windows, if DataLoader worker startup causes trouble, use `--num-workers 0`.

The checkpoint stores the model configuration and class names, so it can be used for datasets with any number of classes.

## Prediction

After training, classify one image:

```powershell
python predict.py path\to\image.jpg

# A checkpoint saved with train.py --output
python predict.py path\to\image.jpg --model checkpoints\flowers.pth
```

By default, `predict.py` reads `best_model.pth` from the project root.

## Project structure

```text
├── src/
│   ├── dataset.py          # ImageFolder loading and transforms
│   └── model.py            # ViT-style classifier implementation
├── prepare_dataset.py      # Kaggle, ZIP, and local dataset preparation
├── train.py                # Training and validation loop
├── predict.py              # Single-image inference
├── check_gpu.py            # CUDA availability check
├── requirements.txt
└── .gitignore
```

## Model

Images are resized to 160 × 160 and normalized to `[-1, 1]`. During training, random horizontal flipping and ±10° rotation provide basic augmentation. The model uses 16 × 16 patches, an embedding size of 256, 8 attention heads, and 10 Transformer encoder layers.

This is an educational, from-scratch model rather than a pretrained production classifier. Dataset quality, class balance, validation accuracy, and licensing should be evaluated for each dataset you use.

## Git hygiene

`.gitignore` excludes downloaded data (`dataset/`), virtual environments, Kaggle credentials, checkpoints, logs, and editor/system files. The included `dataset/.gitkeep` only preserves the empty destination directory; image files remain untracked.

## ChatGPT GitHub Write Test

Hello! I am ChatGPT. This is a test entry added through the GitHub integration.

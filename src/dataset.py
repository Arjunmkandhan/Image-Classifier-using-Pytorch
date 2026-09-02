from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Image size that our neural network will receive
IMAGE_SIZE = 160

# Transformations applied to every image
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),

    # Normalize RGB values
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


def create_dataloaders(
    dataset_path="dataset",
    batch_size=32,
    num_workers=2,
):
    dataset_path = Path(dataset_path)

    train_path = dataset_path / "train"
    val_path = dataset_path / "val"
    if not train_path.is_dir() or not val_path.is_dir():
        raise FileNotFoundError(
            f"Expected '{train_path}' and '{val_path}'. Run prepare_dataset.py first, "
            "or pass --data-dir to train.py."
        )

    train_dataset = datasets.ImageFolder(
        train_path,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        val_path,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )


    if train_dataset.classes != val_dataset.classes:
        raise ValueError("Training and validation folders must contain the same class names.")

    return train_loader, val_loader, train_dataset.classes


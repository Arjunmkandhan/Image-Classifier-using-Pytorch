import torch
from dataset import create_dataloaders


def main():
    train_loader, val_loader, classes = create_dataloaders(
        dataset_path="dataset",
        batch_size=32
    )

    print("Classes:", classes)
    print("Number of training batches:", len(train_loader))
    print("Number of validation batches:", len(val_loader))

    images, labels = next(iter(train_loader))

    print("Image tensor shape:", images.shape)
    print("Label tensor shape:", labels.shape)
    print("Labels:", labels)

    print("Image dtype:", images.dtype)


if __name__ == "__main__":
    main()
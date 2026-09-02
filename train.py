import argparse

import torch
import torch.nn as nn
from torch.optim import AdamW

from src.dataset import create_dataloaders
from src.model import TransformerClassifier


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Training function
# --------------------------------------------------

def train_one_epoch(model, dataloader, loss_function, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:

        # Move data to GPU
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = loss_function(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Statistics
        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# --------------------------------------------------
# Validation function
# --------------------------------------------------

def validate(model, dataloader, loss_function):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # We don't need gradients during validation
    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)

            loss = loss_function(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the Vision Transformer image classifier.")
    parser.add_argument("--data-dir", default="dataset", help="Directory containing train/ and val/ folders.")
    parser.add_argument("--output", default="best_model.pth", help="Path for the best checkpoint.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    print("Using device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # ----------------------------------------------
    # Load dataset
    # ----------------------------------------------

    train_loader, val_loader, classes = create_dataloaders(
        dataset_path=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print("Classes:", classes)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # ----------------------------------------------
    # Create model
    # ----------------------------------------------

    model = TransformerClassifier(
        image_size=160,
        patch_size=16,
        in_channels=3,
        num_classes=len(classes),
        embed_dim=256,
        num_heads=8,
        num_layers=10
    )

    model = model.to(DEVICE)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # ----------------------------------------------
    # Loss function
    # ----------------------------------------------

    loss_function = nn.CrossEntropyLoss()

    # ----------------------------------------------
    # Optimizer
    # ----------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    # ----------------------------------------------
    # Training
    # ----------------------------------------------

    best_val_accuracy = 0.0

    for epoch in range(args.epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            loss_function
        )

        print(
            f"\nEpoch [{epoch + 1}/{args.epochs}]"
        )

        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Train Accuracy: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Val Loss: {val_loss:.4f}"
        )

        print(
            f"Val Accuracy: {val_accuracy * 100:.2f}%"
        )

        # ------------------------------------------
        # Save best model
        # ------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "num_classes": len(classes),
                    "image_size": 160,
                    "patch_size": 16,
                    "embed_dim": 256,
                    "num_heads": 8,
                    "num_layers": 10
                },
                args.output
            )

            print("Saved best model.")


if __name__ == "__main__":
    main()

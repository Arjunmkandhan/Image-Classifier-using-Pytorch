import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import TransformerClassifier


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "best_model.pth"


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

def load_model(model_path):

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    model = TransformerClassifier(
        image_size=checkpoint["image_size"],
        patch_size=checkpoint["patch_size"],
        in_channels=3,
        num_classes=checkpoint.get("num_classes", len(checkpoint["classes"])),
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)

    model.eval()

    return model, checkpoint["classes"]


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

def preprocess_image(image_path):

    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    # Add batch dimension
    image = image.unsqueeze(0)

    return image


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict(image_path, model_path):

    model, classes = load_model(model_path)

    image = preprocess_image(image_path)

    # Move image to GPU
    image = image.to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        # Convert logits → probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = predicted_class.item()
    confidence = confidence.item()

    predicted_label = classes[predicted_class]

    return predicted_label, confidence


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Classify one image with a trained checkpoint.")
    parser.add_argument("image_path", help="Path to the image to classify.")
    parser.add_argument("--model", default=MODEL_PATH, help="Checkpoint path (default: best_model.pth).")
    args = parser.parse_args()

    image_path = Path(args.image_path)

    if not image_path.exists():

        print(
            f"Image not found: {image_path}"
        )

        return

    if not Path(args.model).exists():

        print(
            f"Model not found: {args.model}"
        )

        return

    print("Using device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    label, confidence = predict(
        image_path,
        args.model
    )

    print()
    print("Prediction:", label.upper())
    print(
        f"Confidence: {confidence * 100:.2f}%"
    )


if __name__ == "__main__":
    main()

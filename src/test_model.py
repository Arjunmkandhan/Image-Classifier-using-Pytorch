import torch

from model import TransformerClassifier


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = TransformerClassifier()

    model = model.to(device)

    # Fake batch of 8 images
    images = torch.randn(
        8,
        3,
        128,
        128,
        device=device
    )

    outputs = model(images)

    print("Output shape:", outputs.shape)

    print("Outputs:")
    print(outputs)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )


if __name__ == "__main__":
    main()
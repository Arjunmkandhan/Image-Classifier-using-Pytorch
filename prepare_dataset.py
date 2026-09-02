"""Download or prepare an ImageFolder dataset for training.

The result is always written in the layout expected by train.py:
    <output>/train/<class name>/<images>
    <output>/val/<class name>/<images>
"""

import argparse
import random
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def kaggle_slug(value: str) -> str | None:
    """Return owner/dataset for a Kaggle dataset slug or dataset page URL."""
    value = value.rstrip("/")
    parsed = urllib.parse.urlparse(value)
    if parsed.netloc.endswith("kaggle.com"):
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 3 and parts[0] == "datasets":
            return f"{parts[1]}/{parts[2]}"
        raise ValueError("Use a Kaggle dataset page URL, e.g. kaggle.com/datasets/owner/name")
    if "/" in value and "://" not in value:
        return value
    return None


def download_source(source: str, work_dir: Path) -> Path:
    """Get a source directory from a local path, Kaggle, or a direct ZIP URL."""
    local_source = Path(source)
    if local_source.is_dir():
        return local_source.resolve()

    slug = kaggle_slug(source)
    if slug:
        try:
            import kagglehub
        except ImportError as error:
            raise RuntimeError("Install dependencies first: pip install -r requirements.txt") from error
        print(f"Downloading Kaggle dataset: {slug}")
        try:
            return Path(kagglehub.dataset_download(slug, output_dir=work_dir / "kaggle"))
        except Exception as error:
            raise RuntimeError(
                "Kaggle download failed. Configure your Kaggle API token first; "
                "see the README's Dataset section."
            ) from error

    parsed = urllib.parse.urlparse(source)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("--source must be a local directory, Kaggle slug/URL, or direct HTTP(S) ZIP URL.")
    if not parsed.path.lower().endswith(".zip"):
        raise ValueError("Direct links must point to a .zip archive. Kaggle page URLs are also supported.")

    archive_path = work_dir / "download.zip"
    print(f"Downloading archive from {source}")
    urllib.request.urlretrieve(source, archive_path)
    extract_dir = work_dir / "archive"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(extract_dir)
    return extract_dir


def find_split_root(source_dir: Path) -> Path | None:
    for directory in [source_dir, *source_dir.rglob("*")]:
        if directory.is_dir() and (directory / "train").is_dir() and (directory / "val").is_dir():
            return directory
    return None


def class_directories(source_dir: Path) -> list[Path]:
    return sorted(
        directory for directory in source_dir.iterdir()
        if directory.is_dir() and any(file.suffix.lower() in IMAGE_EXTENSIONS for file in directory.rglob("*"))
    )


def copy_splits(split_root: Path, output_dir: Path) -> None:
    for split in ("train", "val"):
        shutil.copytree(split_root / split, output_dir / split)


def create_splits(source_dir: Path, output_dir: Path, val_fraction: float, seed: int) -> None:
    classes = class_directories(source_dir)
    if len(classes) < 2:
        raise ValueError(
            "Could not find class folders. Provide either train/ and val/ folders, "
            "or a directory where each class has its own image folder."
        )

    random_generator = random.Random(seed)
    for class_dir in classes:
        images = [path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if len(images) < 2:
            raise ValueError(f"Class '{class_dir.name}' needs at least two images to create a validation split.")
        random_generator.shuffle(images)
        val_count = max(1, round(len(images) * val_fraction))
        val_images = set(images[:val_count])
        for image in images:
            split = "val" if image in val_images else "train"
            destination = output_dir / split / class_dir.name / image.relative_to(class_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an image-classification dataset.")
    parser.add_argument("--source", required=True, help="Kaggle slug/page URL, direct ZIP URL, or local dataset directory.")
    parser.add_argument("--output-dir", default="dataset", help="Destination directory (default: dataset).")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation fraction for unsplit data (default: 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for unsplit data (default: 42).")
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1.")

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {output_dir}. Choose another --output-dir or empty it first.")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="image-classifier-") as temporary_dir:
            source_dir = download_source(args.source, Path(temporary_dir))
            split_root = find_split_root(source_dir)
            if split_root:
                copy_splits(split_root, output_dir)
            else:
                create_splits(source_dir, output_dir, args.val_fraction, args.seed)
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    print(f"Dataset prepared at: {output_dir}")


if __name__ == "__main__":
    main()

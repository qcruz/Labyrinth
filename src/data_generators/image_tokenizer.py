"""
Image Tokenizer — Convert images to discrete token sequences for the WM.

Divides images into a grid of patches and quantizes each patch's stroke
density into discrete levels. The resulting token sequence can be fed
directly to the WM's observe_sequence().

Default: 3x3 grid (9 patches) + label token = 10-token sequence.
The 3x3 grid produces ~211 unique patterns (vs ~17 for 2x2),
giving enough discrimination for per-digit signatures.

Supports MNIST (28x28 grayscale). Extensible to other datasets by
changing the grid size and binning strategy.
"""

import gzip
import os
import ssl
import struct
import urllib.request
from pathlib import Path

import numpy as np

# MNIST download URLs
MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}

MNIST_DIR = Path(__file__).parent.parent.parent / "data" / "mnist"


def _download_mnist(data_dir: Path | None = None) -> Path:
    """Download MNIST if not already present. Returns the data directory."""
    data_dir = data_dir or MNIST_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    for name, url in MNIST_URLS.items():
        filepath = data_dir / f"{name}.gz"
        if not filepath.exists():
            print(f"  Downloading {name}...")
            with urllib.request.urlopen(url, context=ctx) as resp:
                filepath.write_bytes(resp.read())

    return data_dir


def _load_mnist_images(filepath: Path) -> np.ndarray:
    """Load MNIST image file, return (N, 28, 28) uint8 array."""
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows, cols)


def _load_mnist_labels(filepath: Path) -> np.ndarray:
    """Load MNIST label file, return (N,) uint8 array."""
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_mnist(data_dir: Path | None = None,
               split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """
    Load MNIST dataset. Downloads if necessary.

    Returns (images, labels) where images is (N, 28, 28) uint8
    and labels is (N,) uint8.
    """
    data_dir = _download_mnist(data_dir)

    if split == "train":
        images = _load_mnist_images(data_dir / "train_images.gz")
        labels = _load_mnist_labels(data_dir / "train_labels.gz")
    else:
        images = _load_mnist_images(data_dir / "test_images.gz")
        labels = _load_mnist_labels(data_dir / "test_labels.gz")

    return images, labels


def tokenize_image(image: np.ndarray, grid_rows: int = 3,
                   grid_cols: int = 3, num_bins: int = 5,
                   threshold: int = 30) -> list[str]:
    """
    Convert a grayscale image to a sequence of patch tokens.

    Each patch is quantized by stroke density (fraction of pixels above
    threshold). Token format: 'r{row}c{col}:{bin}'.

    Args:
        image: 2D numpy array (H, W), values 0-255
        grid_rows, grid_cols: patch grid dimensions
        num_bins: number of stroke density levels
        threshold: pixel value above which counts as "stroke"

    Returns list of tokens, one per patch (row-major order).
    """
    h, w = image.shape
    patch_h = h // grid_rows
    patch_w = w // grid_cols
    tokens = []

    # Bin boundaries for stroke density (0.0 to 1.0)
    bin_edges = np.linspace(0, 1, num_bins + 1)

    for r in range(grid_rows):
        for c in range(grid_cols):
            # Extract patch (handle edge cases for last row/col)
            r_start = r * patch_h
            r_end = h if r == grid_rows - 1 else (r + 1) * patch_h
            c_start = c * patch_w
            c_end = w if c == grid_cols - 1 else (c + 1) * patch_w

            patch = image[r_start:r_end, c_start:c_end]

            # Compute stroke density
            stroke_pixels = np.sum(patch > threshold)
            total_pixels = patch.size
            density = stroke_pixels / total_pixels

            # Bin the density
            bin_idx = int(np.digitize(density, bin_edges[1:-1]))
            bin_idx = min(bin_idx, num_bins - 1)

            tokens.append(f"r{r}c{c}:{bin_idx}")

    return tokens


def generate_mnist_teaching_set(num_per_digit: int = 100,
                                 grid_rows: int = 3, grid_cols: int = 3,
                                 num_bins: int = 5,
                                 split: str = "train") -> list[list[str]]:
    """
    Generate teaching sequences from MNIST images.

    Each sequence: [patch_tokens..., digit:{label}]
    The WM learns which patch patterns co-occur with which digit labels.

    Args:
        num_per_digit: examples per digit class (0-9)
        grid_rows, grid_cols: patch grid dimensions
        num_bins: stroke density levels

    Returns list of token sequences.
    """
    images, labels = load_mnist(split=split)
    sequences = []

    for digit in range(10):
        digit_indices = np.where(labels == digit)[0]
        selected = np.random.choice(
            digit_indices, size=min(num_per_digit, len(digit_indices)),
            replace=False
        )

        for idx in selected:
            patch_tokens = tokenize_image(
                images[idx], grid_rows, grid_cols, num_bins)
            patch_tokens.append(f"digit:{digit}")
            sequences.append(patch_tokens)

    np.random.shuffle(sequences)
    return sequences


def mnist_starter_library(tier: str = "standard",
                           grid_rows: int = 3, grid_cols: int = 3,
                           num_bins: int = 5) -> list[list[str]]:
    """
    Pre-built MNIST teaching sets at different scales.

    Tiers:
      minimal:       50 per digit =   500 sequences
      standard:     200 per digit = 2,000 sequences
      comprehensive: 500 per digit = 5,000 sequences
    """
    counts = {"minimal": 50, "standard": 200, "comprehensive": 500}
    n = counts.get(tier, 200)
    return generate_mnist_teaching_set(
        num_per_digit=n, grid_rows=grid_rows, grid_cols=grid_cols,
        num_bins=num_bins)

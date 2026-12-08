
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

for folder in [BASE / "data", BASE / "data" / "TestCase2"]:
    path = folder / "Mask_00_00.bmp"

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    print("\n" + "=" * 60)
    print("FOLDER:", folder.name)
    print("SHAPE:", mask.shape)

    for channel in range(3):
        values, counts = np.unique(
            mask[:, :, channel],
            return_counts=True
        )

        print(f"\nCHANNEL {channel} UNIQUE VALUES:")
        print(dict(zip(values.tolist(), counts.tolist())))

    # Inspect most frequent complete pixel colors
    pixels = mask.reshape(-1, 3)
    colors, counts = np.unique(
        pixels,
        axis=0,
        return_counts=True
    )

    order = np.argsort(counts)[::-1]

    print("\nTOP 20 COMPLETE PIXEL COLORS (BGR):")

    for index in order[:20]:
        print(
            colors[index].tolist(),
            "count =",
            int(counts[index])
        )

    # Check whether channel combinations encode grayscale labels
    print("\nCHANNEL EQUALITY:")
    print("B == G:", np.array_equal(mask[:, :, 0], mask[:, :, 1]))
    print("G == R:", np.array_equal(mask[:, :, 1], mask[:, :, 2]))

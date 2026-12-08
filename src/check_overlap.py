
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

for folder in [BASE / "data", BASE / "data" / "TestCase2"]:
    print("\n==========", folder.name, "==========")

    fg = cv2.imread(str(folder / "FG_00.png"))
    mask = cv2.imread(str(folder / "Mask_00_00.bmp"))

    labels = mask[:, :, 2]
    fg_gray = cv2.cvtColor(fg, cv2.COLOR_BGR2GRAY)

    fg_pixels = fg_gray > 5
    mask_pixels = labels > 0

    print("FG visible pixels:", np.count_nonzero(fg_pixels))
    print("Mask labelled pixels:", np.count_nonzero(mask_pixels))
    print("Overlap pixels:", np.count_nonzero(fg_pixels & mask_pixels))

    values, counts = np.unique(labels, return_counts=True)

    print("\nComponent stencil IDs:")
    for value, count in zip(values, counts):
        if value != 0:
            print(f"ID {value}: {count} pixels")

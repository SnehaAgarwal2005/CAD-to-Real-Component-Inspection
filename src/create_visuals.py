
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

for folder in [BASE / "data", BASE / "data" / "TestCase2"]:
    bg = cv2.imread(str(folder / "BG_00.png"))
    fg = cv2.imread(str(folder / "FG_00.png"))
    mask = cv2.imread(
        str(folder / "Mask_00_00.bmp"),
        cv2.IMREAD_UNCHANGED
    )

    labels = mask[:, :, 2]

    # Give each stencil ID a distinct colour
    color_mask = np.zeros_like(bg)

    for label in np.unique(labels):
        if label == 0:
            continue

        rng = np.random.default_rng(int(label))
        color = rng.integers(50, 256, size=3).tolist()
        color_mask[labels == label] = color

    # Blend coloured mask with the base image
    overlay = bg.copy()
    active = labels > 0

    overlay[active] = (
        0.45 * bg[active] + 0.55 * color_mask[active]
    ).astype(np.uint8)

    # Resize images for easy viewing
    def resize(img):
        return cv2.resize(img, (600, 450))

    bg_small = resize(bg)
    fg_small = resize(fg)
    mask_small = resize(color_mask)
    overlay_small = resize(overlay)

    combined = np.vstack([
        np.hstack([bg_small, fg_small]),
        np.hstack([mask_small, overlay_small])
    ])

    name = folder.name
    output_path = OUT / f"{name}_visual_comparison.png"

    cv2.imwrite(str(output_path), combined)
    print("Saved:", output_path)

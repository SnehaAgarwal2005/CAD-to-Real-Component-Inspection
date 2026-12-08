
import cv2
import json
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "outputs"
OUTPUT.mkdir(exist_ok=True)

for folder in [BASE / "data", BASE / "data" / "TestCase2"]:

    print("\n" + "=" * 65)
    print("ANALYZING:", folder.name)
    print("=" * 65)

    bg = cv2.imread(str(folder / "BG_00.png"), cv2.IMREAD_UNCHANGED)
    fg = cv2.imread(str(folder / "FG_00.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(
        str(folder / "Mask_00_00.bmp"),
        cv2.IMREAD_UNCHANGED
    )

    if bg is None or fg is None or mask is None:
        print("Could not load all images.")
        continue

    # Check whether mask channels are identical
    print("Mask shape:", mask.shape)

    if mask.ndim == 3:
        print(
            "Channels identical:",
            np.array_equal(mask[:, :, 0], mask[:, :, 1])
            and np.array_equal(mask[:, :, 1], mask[:, :, 2])
        )
        labels = mask[:, :, 0]
    else:
        labels = mask

    values, counts = np.unique(labels, return_counts=True)

    json_path = next(folder.glob("*.json"))

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping = next(iter(data.values()))

    names = {
        item["StencilValue"]: item["Name"]
        for item in mapping
    }

    print("\nPART PIXEL COUNTS:")
    for value, count in zip(values, counts):
        if value == 0:
            continue

        print(
            f"Stencil {value:2}: "
            f"{names.get(int(value), 'UNKNOWN')} "
            f"-> {count} pixels"
        )

    # Create visual previews
    def save_preview(image, filename, interpolation=cv2.INTER_AREA):
        height, width = image.shape[:2]
        scale = min(1200 / width, 900 / height)
        new_size = (int(width * scale), int(height * scale))

        preview = cv2.resize(
            image, new_size, interpolation=interpolation
        )

        path = OUTPUT / f"{folder.name}_{filename}"
        cv2.imwrite(str(path), preview)
        print("Saved:", path)

    save_preview(bg, "BG_preview.png")
    save_preview(fg, "FG_preview.png")

    # Colorize mask for easier viewing
    colored = np.zeros(
        (labels.shape[0], labels.shape[1], 3),
        dtype=np.uint8
    )

    for value in values:
        if value == 0:
            continue

        color = tuple(
            int(x) for x in np.random.default_rng(int(value)).integers(
                50, 256, size=3
            )
        )
        colored[labels == value] = color

    save_preview(
        colored,
        "Mask_preview.png",
        cv2.INTER_NEAREST
    )

print("\nImage analysis complete.")

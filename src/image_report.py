
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

for folder in [BASE / "data", BASE / "data" / "TestCase2"]:
    print("\n", "=" * 50)
    print("FOLDER:", folder.name)

    for filename in ["BG_00.png", "FG_00.png"]:
        path = folder / filename
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if img is None:
            continue

        print("\nIMAGE:", filename)
        print("Dimensions:", img.shape)

        for channel in range(min(img.shape[2], 4)):
            values = img[:, :, channel]

            print(
                f"Channel {channel}: "
                f"min={values.min()}, "
                f"max={values.max()}, "
                f"mean={values.mean():.2f}"
            )

        print("Center pixel:", img[
            img.shape[0] // 2,
            img.shape[1] // 2
        ].tolist())

        print("Corner pixel:", img[0, 0].tolist())

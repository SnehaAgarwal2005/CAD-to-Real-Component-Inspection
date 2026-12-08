
import cv2
import json
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FOLDERS = [BASE / "data", BASE / "data" / "TestCase2"]

for folder in FOLDERS:
    print("\n" + "=" * 60)
    print("FOLDER:", folder.name)
    print("=" * 60)

    if not folder.exists():
        continue

    for filename in ["BG_00.png", "FG_00.png", "Mask_00_00.bmp"]:
        path = folder / filename

        if path.exists():
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

            if img is not None:
                print(f"\n{filename}")
                print("Shape:", img.shape)
                print("Data type:", img.dtype)

                if "Mask" in filename:
                    values, counts = np.unique(
                        img, return_counts=True
                    )
                    print("Unique pixel values:", values.tolist())
                    print("Pixel counts:", counts.tolist())

    json_path = folder / "0000.json"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print("\nJSON TOP-LEVEL KEYS:")
        print(list(data.keys()))

        def find_stencils(obj):
            if isinstance(obj, dict):
                if "StencilValue" in obj and "Name" in obj:
                    print(
                        obj["StencilValue"],
                        "->",
                        obj["Name"]
                    )
                for value in obj.values():
                    find_stencils(value)

            elif isinstance(obj, list):
                for item in obj:
                    find_stencils(item)

        print("\nPART-TO-STENCIL MAPPING:")
        find_stencils(data)

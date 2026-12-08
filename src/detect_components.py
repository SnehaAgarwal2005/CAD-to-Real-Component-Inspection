
import cv2
import json
import csv
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "TestCase2"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

# Load component mapping
json_path = DATA / "0000.json"

with open(json_path, "r", encoding="utf-8") as file:
    mapping = json.load(file)

components = next(iter(mapping.values()))

# Load images and mask
bg = cv2.imread(str(DATA / "BG_00.png"))
fg = cv2.imread(str(DATA / "FG_00.png"))
mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if bg is None or fg is None or mask is None:
    raise FileNotFoundError("Could not load one or more dataset images.")

# Stencil labels are stored in the third channel
labels = mask[:, :, 2]

results = []
overlay = bg.copy()

rng = np.random.default_rng(42)

for component in components:
    name = component["Name"]
    stencil_id = int(component["StencilValue"])

    component_mask = labels == stencil_id
    pixel_count = int(np.count_nonzero(component_mask))

    # Calculate bounding box
    points = cv2.findNonZero(component_mask.astype(np.uint8))

    if points is not None:
        x, y, w, h = cv2.boundingRect(points)
        bbox = f"{x},{y},{w},{h}"

        # Draw coloured component region
        color = rng.integers(60, 256, size=3).tolist()
        overlay[component_mask] = (
            0.45 * overlay[component_mask]
            + 0.55 * np.array(color)
        ).astype(np.uint8)

        cv2.rectangle(
            overlay, (x, y), (x + w, y + h), color, 3
        )

        status = "MASK_REGION_PRESENT"
    else:
        bbox = ""
        status = "NO_MASK_REGION"

    results.append({
        "component_name": name,
        "stencil_id": stencil_id,
        "pixel_count": pixel_count,
        "bounding_box_xywh": bbox,
        "mask_status": status
    })

# Save CSV report
csv_path = OUTPUT / "TestCase2_component_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

# Save highlighted image
image_path = OUTPUT / "TestCase2_detected_components.png"
cv2.imwrite(str(image_path), overlay)

# Print summary
print("\nCOMPONENT DETECTION REPORT")
print("=" * 65)

for item in results:
    print(
        f'{item["stencil_id"]:2} | '
        f'{item["component_name"]:22} | '
        f'{item["pixel_count"]:8} pixels | '
        f'{item["mask_status"]}'
    )

present = sum(
    item["pixel_count"] > 0 for item in results
)

print("\nTOTAL COMPONENTS:", len(results))
print("WITH MASK REGIONS:", present)
print("WITHOUT MASK REGIONS:", len(results) - present)

print("\nSaved CSV:", csv_path)
print("Saved image:", image_path)

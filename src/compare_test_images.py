
import cv2
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

files = [
    ("Reference BG", "BG_00.png"),
    ("Test Image 1", "BG_00_TestImage.png"),
    ("Test Image 2", "BG_00_TestImage2.png"),
    ("Test Image 3", "BG_00_TestImage3.png"),
]

panels = []

for title, filename in files:
    path = DATA / filename
    image = cv2.imread(str(path))

    if image is None:
        print("Could not load:", filename)
        continue

    h, w = image.shape[:2]

    # Fit image inside a 600 x 600 panel
    scale = min(600 / w, 600 / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    panel = np.full((650, 620, 3), 255, dtype=np.uint8)

    x = (620 - new_w) // 2
    y = 35 + (600 - new_h) // 2

    panel[y:y + new_h, x:x + new_w] = resized

    cv2.putText(
        panel, title, (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 0, 0), 2
    )

    panels.append(panel)

if len(panels) == 4:
    top = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:])
    result = np.vstack([top, bottom])

    output_path = OUTPUT / "test_image_comparison.png"
    cv2.imwrite(str(output_path), result)

    print("Saved:", output_path)
else:
    print("Expected four images. Check the data folder.")

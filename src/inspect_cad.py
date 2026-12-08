import cv2
import numpy as np
import json
import csv
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "TestCase2"
OUTPUT = BASE / "outputs" / "cad_inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

PRESENT_THRESHOLD = 0.60
ABSENT_THRESHOLD = 0.50
MIN_PIXELS = 100

COLORS = {
    "PRESENT": (0, 200, 0),
    "ABSENT": (0, 0, 255),
    "UNCERTAIN": (0, 215, 255),
    "NOT_VISIBLE": (150, 150, 150)
}

# ==========================================
# LOAD DATASET
# ==========================================

real = cv2.imread(str(DATA / "BG_00.png"))
cad = cv2.imread(str(DATA / "FG_00.png"))

mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if real is None or cad is None or mask is None:
    raise FileNotFoundError(
        "Dataset files missing. Check data/TestCase2."
    )

labels = mask[:, :, 2] if mask.ndim == 3 else mask

with open(DATA / "0000.json", encoding="utf-8") as f:
    mapping = json.load(f)

components = next(iter(mapping.values()))

H, W = real.shape[:2]

if labels.shape != (H, W) or cad.shape[:2] != (H, W):
    raise ValueError("Image dimensions do not match")

real_output = real.copy()
cad_output = cad.copy()

gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

results = []

# ==========================================
# CONNECTED COMPONENT ANALYSIS
# ==========================================

def largest_region(region):

    count, cc, stats, centers = (
        cv2.connectedComponentsWithStats(
            region,
            connectivity=8
        )
    )

    if count <= 1:
        return None

    index = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    return (cc == index).astype(np.uint8)


# ==========================================
# FASTENER PRESENCE VERIFICATION
# ==========================================

def inspect_fastener(region):

    x, y, w, h = cv2.boundingRect(region)

    padding = max(
        10,
        int(max(w, h) * 0.25)
    )

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(W, x + w + padding)
    y2 = min(H, y + h + padding)

    roi = gray[y1:y2, x1:x2]

    local_mask = region[y1:y2, x1:x2]

    # Adaptive erosion and dilation
    radius = max(
        2,
        int(min(w, h) * 0.15)
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1)
    )

    inner = cv2.erode(
        local_mask,
        kernel
    ) > 0

    outer = (
        (cv2.dilate(local_mask, kernel) > 0)
        & (local_mask == 0)
    )

    if inner.sum() < 30 or outer.sum() < 30:
        return "UNCERTAIN", {}

    inside = roi[inner].astype(np.float32)
    outside = roi[outer].astype(np.float32)

    # Feature 1: Local brightness contrast
    contrast = float(
        inside.mean() - outside.mean()
    )

    # Feature 2: Surface texture
    texture = float(inside.std())

    # Feature 3: Internal edge density
    blurred = cv2.GaussianBlur(
        roi,
        (3, 3),
        0
    )

    edges = cv2.Canny(
        blurred,
        20,
        60
    )

    edge_density = float(
        np.count_nonzero(edges[inner])
        / inner.sum()
    )

    # Feature 4: Metallic highlight evidence
    highlight = float(
        np.mean(
            inside > np.median(outside) + 20
        )
    )

    # Normalize feature scores
    texture_score = np.clip(
        texture / 20,
        0,
        1
    )

    edge_score = np.clip(
        edge_density / 0.12,
        0,
        1
    )

    highlight_score = np.clip(
        highlight / 0.20,
        0,
        1
    )

    # Weighted presence score
    presence_score = float(
        0.45 * texture_score
        + 0.30 * edge_score
        + 0.25 * highlight_score
    )

    # Experimental classification rules
    if presence_score >= PRESENT_THRESHOLD:

        status = "PRESENT"

    elif (
        presence_score <= ABSENT_THRESHOLD
        and contrast < -2
    ):

        status = "ABSENT"

    else:

        status = "UNCERTAIN"

    return status, {
        "contrast": round(contrast, 3),
        "texture": round(texture, 3),
        "edge_density": round(edge_density, 4),
        "highlight": round(highlight, 4),
        "presence_score": round(presence_score, 4)
    }


# ==========================================
# VISUALIZATION FUNCTION
# ==========================================

def highlight_component(
    canvas,
    region,
    stencil,
    status,
    show_label=False
):

    color = COLORS[status]

    selected = region > 0

    # Transparent component highlighting
    canvas[selected] = (
        canvas[selected] * 0.80
        + np.array(color) * 0.20
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        canvas,
        contours,
        -1,
        color,
        3
    )

    if show_label:

        x, y, w, h = cv2.boundingRect(region)

        cv2.rectangle(
            canvas,
            (x, y),
            (x + w, y + h),
            color,
            4
        )

        label = f"ID {stencil}: {status}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.85
        thickness = 2

        (tw, th), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        tx = min(x, max(0, W - tw - 10))
        ty = max(th + 10, y - 12)

        cv2.rectangle(
            canvas,
            (tx, ty - th - 7),
            (tx + tw + 8, ty + baseline + 3),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            canvas,
            label,
            (tx + 4, ty),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )


# ==========================================
# COMPONENT INSPECTION
# ==========================================

print("\nCAD-TO-REAL COMPONENT INSPECTION")
print("=" * 90)

for component in components:

    name = component["Name"]
    stencil = int(component["StencilValue"])

    region = (
        labels == stencil
    ).astype(np.uint8)

    total_pixels = int(region.sum())

    largest_pixels = 0
    metrics = {}
    bbox = ""

    if total_pixels == 0:

        status = "NOT_VISIBLE"

    else:

        region = largest_region(region)

        if region is None:

            status = "NOT_VISIBLE"

        else:

            largest_pixels = int(region.sum())

            x, y, w, h = cv2.boundingRect(region)

            bbox = f"{x},{y},{w},{h}"

            if largest_pixels < MIN_PIXELS:

                status = "UNCERTAIN"

            elif "bolt" in name.lower():

                status, metrics = inspect_fastener(
                    region
                )

            else:

                # Non-bolt components require
                # separate verification methods.
                status = "UNCERTAIN"

            show_label = (
                "bolt" in name.lower()
                and largest_pixels >= MIN_PIXELS
            )

            highlight_component(
                real_output,
                region,
                stencil,
                status,
                show_label
            )

            highlight_component(
                cad_output,
                region,
                stencil,
                status,
                show_label
            )

    results.append({
        "component_name": name,
        "stencil_id": stencil,
        "total_pixels": total_pixels,
        "largest_region_pixels": largest_pixels,
        "bounding_box_xywh": bbox,
        "contrast": metrics.get("contrast", ""),
        "texture": metrics.get("texture", ""),
        "edge_density": metrics.get(
            "edge_density", ""
        ),
        "highlight": metrics.get(
            "highlight", ""
        ),
        "presence_score": metrics.get(
            "presence_score", ""
        ),
        "status": status
    })

    score = metrics.get("presence_score", "N/A")

    print(
        f"{stencil:2} | "
        f"{name:25} | "
        f"Score: {str(score):8} | "
        f"{status}"
    )


# ==========================================
# INSPECTION SUMMARY
# ==========================================

summary = {
    status: sum(
        r["status"] == status
        for r in results
    )
    for status in COLORS
}

print("\nINSPECTION SUMMARY")
print("=" * 50)

print("Total components:", len(results))

for status, count in summary.items():

    print(f"{status}: {count}")


# ==========================================
# SAVE CSV REPORT
# ==========================================

report = OUTPUT / "TestCase2_final_report.csv"

with open(
    report,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# SAVE JSON REPORT
# ==========================================

json_report = {
    "test_case": "TestCase2",
    "total_components": len(results),
    "summary": summary,
    "thresholds": {
        "present": PRESENT_THRESHOLD,
        "absent": ABSENT_THRESHOLD
    },
    "components": results
}

with open(
    OUTPUT / "TestCase2_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        json_report,
        f,
        indent=4
    )


# ==========================================
# SAVE HIGHLIGHTED IMAGES
# ==========================================

cv2.imwrite(
    str(OUTPUT / "TestCase2_real_inspected.png"),
    real_output
)

cv2.imwrite(
    str(OUTPUT / "TestCase2_cad_inspected.png"),
    cad_output
)


# ==========================================
# CREATE SIDE-BY-SIDE COMPARISON
# ==========================================

display_width = 1000

display_height = int(
    H * display_width / W
)

cad_preview = cv2.resize(
    cad_output,
    (display_width, display_height),
    interpolation=cv2.INTER_AREA
)

real_preview = cv2.resize(
    real_output,
    (display_width, display_height),
    interpolation=cv2.INTER_AREA
)

header_height = 100
footer_height = 150

comparison = np.full(
    (
        display_height + header_height + footer_height,
        display_width * 2,
        3
    ),
    25,
    dtype=np.uint8
)

comparison[
    header_height:header_height + display_height,
    :display_width
] = cad_preview

comparison[
    header_height:header_height + display_height,
    display_width:
] = real_preview

font = cv2.FONT_HERSHEY_SIMPLEX

cv2.putText(
    comparison,
    "CAD-TO-REAL COMPONENT INSPECTION",
    (35, 38),
    font,
    1.1,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)

cv2.putText(
    comparison,
    "CAD Reference",
    (35, 80),
    font,
    0.85,
    (220, 220, 220),
    2
)

cv2.putText(
    comparison,
    "Real Photograph - TestCase2",
    (display_width + 35, 80),
    font,
    0.85,
    (220, 220, 220),
    2
)

legend_y = header_height + display_height + 45

legend_items = [
    ("PRESENT", 35),
    ("ABSENT", 480),
    ("UNCERTAIN", 920),
    ("NOT_VISIBLE", 1410)
]

for status, lx in legend_items:

    color = COLORS[status]

    cv2.rectangle(
        comparison,
        (lx, legend_y - 20),
        (lx + 30, legend_y + 10),
        color,
        -1
    )

    text = (
        f"{status}: "
        f"{summary[status]}"
    )

    cv2.putText(
        comparison,
        text,
        (lx + 45, legend_y + 4),
        font,
        0.75,
        (255, 255, 255),
        2
    )

cv2.putText(
    comparison,
    "Method: CAD stencil mapping + texture + edge density + local contrast",
    (35, legend_y + 55),
    font,
    0.75,
    (200, 200, 200),
    2
)

cv2.imwrite(
    str(OUTPUT / "TestCase2_final_comparison.png"),
    comparison
)

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)

print("CSV report:", report)
print("JSON report:", OUTPUT / "TestCase2_results.json")
print("Output folder:", OUTPUT)

print("\nGenerated files:")

for file in sorted(OUTPUT.iterdir()):

    if file.is_file():
        print("-", file.name)

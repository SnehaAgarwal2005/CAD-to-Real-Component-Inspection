
import cv2
import numpy as np
import json
import csv

from pathlib import Path
from skimage.metrics import structural_similarity

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs" / "inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Initial thresholds - to be calibrated after testing
PRESENT_THRESHOLD = 0.18
CHANGE_THRESHOLD = 0.38
MIN_PIXELS = 100


def load_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return image


# Load reference photograph and CAD
reference = load_image(DATA / "BG_00.png")
cad = load_image(DATA / "FG_00.png")

mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if mask is None:
    raise FileNotFoundError("CAD mask not found")

labels = mask[:, :, 2] if mask.ndim == 3 else mask

with open(DATA / "0000.json", encoding="utf-8") as f:
    mapping = json.load(f)

components = next(iter(mapping.values()))

height, width = reference.shape[:2]

if labels.shape != (height, width):
    raise ValueError("Reference and mask dimensions differ")


def align_image(test):
    # Small affine registration for nearly identical views
    test = cv2.resize(test, (width, height))

    scale = min(1.0, 1000 / width)

    size = (
        int(width * scale),
        int(height * scale)
    )

    ref_gray = cv2.cvtColor(
        cv2.resize(reference, size),
        cv2.COLOR_BGR2GRAY
    )

    test_gray = cv2.cvtColor(
        cv2.resize(test, size),
        cv2.COLOR_BGR2GRAY
    )

    warp = np.eye(2, 3, dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        100,
        1e-6
    )

    try:
        correlation, warp = cv2.findTransformECC(
            ref_gray,
            test_gray,
            warp,
            cv2.MOTION_AFFINE,
            criteria
        )

        warp[:, 2] /= scale

        aligned = cv2.warpAffine(
            test,
            warp,
            (width, height),
            flags=cv2.INTER_LINEAR |
                  cv2.WARP_INVERSE_MAP
        )

        print(f"Alignment correlation: {correlation:.4f}")

        return aligned, correlation

    except cv2.error:
        print("Warning: Registration failed")
        return test, None


def inspect(test_path):

    print("\n" + "=" * 65)
    print("INSPECTING:", test_path.name)
    print("=" * 65)

    test = load_image(test_path)
    test, alignment = align_image(test)

    ref_gray = cv2.cvtColor(
        reference, cv2.COLOR_BGR2GRAY
    )

    test_gray = cv2.cvtColor(
        test, cv2.COLOR_BGR2GRAY
    )

    # Reduce minor lighting differences
    ref_gray = cv2.GaussianBlur(ref_gray, (3, 3), 0)
    test_gray = cv2.GaussianBlur(test_gray, (3, 3), 0)

    ref_edges = cv2.Canny(ref_gray, 50, 150)
    test_edges = cv2.Canny(test_gray, 50, 150)

    kernel = np.ones((5, 5), np.uint8)

    ref_edges = cv2.dilate(ref_edges, kernel)
    test_edges = cv2.dilate(test_edges, kernel)

    real_output = test.copy()
    cad_output = cad.copy()

    results = []

    for component in components:

        name = component["Name"]
        stencil = component["StencilValue"]

        region = (labels == stencil).astype(np.uint8)

        pixels = int(np.count_nonzero(region))

        score = None
        ssim_loss = None
        edge_loss = None

        if pixels == 0:
            status = "NOT_VISIBLE"

        elif pixels < MIN_PIXELS:
            status = "UNCERTAIN_SMALL_REGION"

        else:

            x, y, w, h = cv2.boundingRect(region)

            padding = 12

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)

            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)

            ref_roi = ref_gray[y1:y2, x1:x2]
            test_roi = test_gray[y1:y2, x1:x2]

            roi_mask = region[y1:y2, x1:x2] > 0

            _, similarity_map = structural_similarity(
                ref_roi,
                test_roi,
                data_range=255,
                full=True
            )

            similarity = float(
                similarity_map[roi_mask].mean()
            )

            ssim_loss = float(
                np.clip(1 - similarity, 0, 1)
            )

            re = ref_edges[y1:y2, x1:x2] > 0
            te = test_edges[y1:y2, x1:x2] > 0

            edge_union = np.count_nonzero(
                (re | te) & roi_mask
            )

            edge_intersection = np.count_nonzero(
                (re & te) & roi_mask
            )

            edge_loss = (
                1 - edge_intersection / edge_union
                if edge_union > 0 else 0
            )

            score = (
                0.75 * ssim_loss +
                0.25 * edge_loss
            )

            if alignment is None or alignment < 0.85:
                status = "UNCERTAIN_ALIGNMENT"

            elif score < PRESENT_THRESHOLD:
                status = "PRESENT_CANDIDATE"

            elif score >= CHANGE_THRESHOLD:
                status = "MISSING_OR_MODIFIED"

            else:
                status = "UNCERTAIN"

        if status == "PRESENT_CANDIDATE":
            color = (0, 200, 0)

        elif status == "MISSING_OR_MODIFIED":
            color = (0, 0, 255)

        else:
            color = (0, 215, 255)

        if pixels > 0:

            contours, _ = cv2.findContours(
                region,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for canvas in [real_output, cad_output]:

                selected = region > 0

                canvas[selected] = (
                    canvas[selected] * 0.65 +
                    np.array(color) * 0.35
                ).astype(np.uint8)

                cv2.drawContours(
                    canvas, contours, -1, color, 3
                )

            # Label changed components
            if status == "MISSING_OR_MODIFIED":

                x, y, w, h = cv2.boundingRect(region)

                cv2.rectangle(
                    real_output,
                    (x, y),
                    (x + w, y + h),
                    color,
                    5
                )

                cv2.putText(
                    real_output,
                    f"ID {stencil}",
                    (x, max(35, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    color,
                    3
                )

        results.append({
            "component_name": name,
            "stencil_id": stencil,
            "pixel_count": pixels,
            "ssim_loss": (
                round(ssim_loss, 4)
                if ssim_loss is not None else ""
            ),
            "edge_loss": (
                round(edge_loss, 4)
                if edge_loss is not None else ""
            ),
            "change_score": (
                round(score, 4)
                if score is not None else ""
            ),
            "status": status
        })

        score_text = (
            f"{score:.4f}" if score is not None else "N/A"
        )

        print(
            f"{stencil:2} | {name:24} | "
            f"{score_text:8} | {status}"
        )

    stem = test_path.stem

    report_path = OUTPUT / f"{stem}_report.csv"

    with open(
        report_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    cv2.imwrite(
        str(OUTPUT / f"{stem}_real.png"),
        real_output
    )

    cv2.imwrite(
        str(OUTPUT / f"{stem}_cad.png"),
        cad_output
    )

    print("\nSUMMARY")

    for status in sorted({r["status"] for r in results}):

        count = sum(
            r["status"] == status for r in results
        )

        print(f"{status}: {count}")

    print("Report saved:", report_path)


# Reference self-test for baseline validation
inspect(DATA / "BG_00.png")

# Inspect all supplied modified photographs
for test_path in sorted(DATA.glob("BG_00_TestImage*.png")):
    inspect(test_path)

print("\nInspection completed.")
print("Outputs:", OUTPUT)

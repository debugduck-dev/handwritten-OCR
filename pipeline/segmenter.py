"""OpenCV ink extraction, clutter removal, tilt-aware multi-line clustering, and symbol segmentation.

Lesson note — Why Segmentation & Geometry Matter:
    Our CNN classifies ONE 32x32 symbol at a time. Turning a real photo or canvas
    drawing into clean input tiles requires solving four practical CV problems:
      1. Ink extraction: separate dark pen ink from uneven lighting/shadows on paper.
      2. Multi-stroke merging: '=' has 2 bars and '÷' has 3 pieces; we merge
         vertically aligned strokes so '=' doesn't split into two '-' signs.
      3. Clutter & crop handling: ignore unrelated objects along photo edges
         (like a pen or notebook margin) or restrict to the user's crop box.
      4. Tilt-aware multi-line clustering: handwritten equations on blank paper
         often tilt slightly. Deskewing symbol centers by the median stroke slope
         before clustering rows keeps Line 1 and Line 2 cleanly separated and lets
         us detect raised exponents (like x²) accurately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ml.preprocess import normalize_symbol_crop


@dataclass
class SegmentedSymbol:
    """One isolated symbol extracted from the canvas or photo."""

    index: int
    bbox: tuple[int, int, int, int]                    # (x, y, w, h) inside cropped image
    normalized_crop: np.ndarray                        # 32x32 uint8 white-on-black tile for the CNN
    raw_crop: np.ndarray                               # Tight mask-isolated grayscale crop
    line_index: int = 0                                # 0-based reading line index
    deskew_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x0, y0, x1, y1) deskewed


def extract_ink_image(
    image_bytes: bytes,
    source_mode: str = "auto",
    crop_box: tuple[float, float, float, float] | None = None,
    adaptive_c: int = 13,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int, int, int], str]:
    """Decode PNG/JPG bytes, optionally apply normalized crop_box, and extract ink.

    Args:
        image_bytes: Raw image bytes.
        source_mode: 'auto', 'canvas', or 'photo'.
        crop_box: Optional normalized (x, y, w, h) in 0..1 on the downscaled full image.

    Returns:
        (ink_gray_uint8, binary_mask_uint8, full_size_wh, crop_rect_px_xywh, effective_mode)
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Could not decode image bytes.")

    # Downscale huge smartphone photos so adaptive thresholding stays crisp & fast
    h, w = raw.shape[:2]
    max_dim = 1400
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        raw = cv2.resize(raw, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    full_h, full_w = raw.shape[:2]
    full_size = (full_w, full_h)
    crop_rect_px = (0, 0, full_w, full_h)
    slice_bounds: tuple[int, int, int, int] | None = None

    if crop_box is not None:
        nx, ny, nw, nh = crop_box
        if nw > 0.01 and nh > 0.01:
            cx0 = max(0, min(full_w - 1, int(round(nx * full_w))))
            cy0 = max(0, min(full_h - 1, int(round(ny * full_h))))
            cx1 = max(cx0 + 1, min(full_w, int(round((nx + nw) * full_w))))
            cy1 = max(cy0 + 1, min(full_h, int(round((ny + nh) * full_h))))
            slice_bounds = (cx0, cy0, cx1, cy1)
            crop_rect_px = (cx0, cy0, cx1 - cx0, cy1 - cy0)

    def _apply_crop(ink_arr: np.ndarray, bin_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if slice_bounds is None:
            return ink_arr, bin_arr
        cx0, cy0, cx1, cy1 = slice_bounds
        return ink_arr[cy0:cy1, cx0:cx1], bin_arr[cy0:cy1, cx0:cx1]

    # Case 1: Transparent PNG from HTML canvas -> alpha channel IS the anti-aliased ink!
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        if float((alpha < 20).mean()) > 0.15:
            ink = alpha.copy()
            _, binary = cv2.threshold(ink, 25, 255, cv2.THRESH_BINARY)
            ink, binary = _apply_crop(ink, binary)
            return ink, binary, full_size, crop_rect_px, "canvas"
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw.copy()

    # Determine if background is light (paper / white canvas) or dark (blackboard)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    light_bg = float(np.median(border)) >= 127.0

    effective_mode = source_mode
    if effective_mode == "auto":
        border_std = float(np.std(border))
        effective_mode = "photo" if border_std > 8.0 else "canvas"

    if effective_mode == "canvas":
        ink = (255 - gray) if light_bg else gray.copy()
        bg_floor = float(np.percentile(ink, 50))
        ink = np.clip(ink.astype(np.float32) - bg_floor, 0, 255).astype(np.uint8)
        _, binary = cv2.threshold(ink, 28, 255, cv2.THRESH_BINARY)
        ink, binary = _apply_crop(ink, binary)
        return ink, binary, full_size, crop_rect_px, "canvas"

    # Photo mode: threshold on full photo first so lighting context & block size stay consistent
    work = gray if light_bg else (255 - gray)
    blur = cv2.GaussianBlur(work, (5, 5), 0)
    block = min(61, max(35, (min(work.shape[:2]) // 8) | 1)) | 1
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block,
        C=adaptive_c,
    )
    # Remove tiny paper specks ONLY (no morphological closing so tight '=' bars stay distinct)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    inv = 255 - work
    ink = cv2.bitwise_and(inv, binary)
    if ink.max() > 0:
        ink = np.where(binary > 0, np.maximum(ink, 180), 0).astype(np.uint8)
    ink, binary = _apply_crop(ink, binary)
    return ink, binary, full_size, crop_rect_px, "photo"


def _should_merge_groups(
    g1: dict,
    g2: dict,
    ref_height: float,
) -> bool:
    """Decide whether two component groups belong to the same multi-stroke symbol (=, ÷, etc.)."""
    x1a, y1a, x2a, y2a = g1["x0"], g1["y0"], g1["x1"], g1["y1"]
    x1b, y1b, x2b, y2b = g2["x0"], g2["y0"], g2["x1"], g2["y1"]

    wa, ha = x2a - x1a, y2a - y1a
    wb, hb = x2b - x1b, y2b - y1b

    overlap_x = min(x2a, x2b) - max(x1a, x1b)
    overlap_y = min(y2a, y2b) - max(y1a, y1b)
    gap_y = max(0, max(y1a, y1b) - min(y2a, y2b))

    min_w = max(1, min(wa, wb))
    x_overlap_ratio = overlap_x / float(min_w)

    # Rule 1: Vertically stacked pieces with strong horizontal alignment (=, ÷, disconnected strokes)
    max_allowed_gap = max(0.85 * ref_height, 0.85 * max(wa, wb), 22.0)
    if x_overlap_ratio >= 0.45 and gap_y <= max_allowed_gap:
        combined_h = max(y2a, y2b) - min(y1a, y1b)
        if combined_h <= max(2.2 * ref_height, 1.8 * max(wa, wb), 40.0):
            return True

    # Rule 2: One component sits right inside another's bounding box (e.g. broken loop / cross piece)
    if overlap_x > 0 and overlap_y > 0:
        cx_a, cy_a = 0.5 * (x1a + x2a), 0.5 * (y1a + y2a)
        cx_b, cy_b = 0.5 * (x1b + x2b), 0.5 * (y1b + y2b)
        a_in_b = (x1b <= cx_a <= x2b) and (y1b <= cy_a <= y2b)
        b_in_a = (x1a <= cx_b <= x2a) and (y1a <= cy_b <= y2a)
        if a_in_b or b_in_a:
            return True

    return False


def _filter_distant_stray_clusters(groups: list[dict], ref_height: float) -> list[dict]:
    """Drop tiny isolated clusters far away from the main math region (e.g., smudges)."""
    if len(groups) <= 3:
        return groups

    max_gap = max(4.2 * ref_height, 90.0)
    n = len(groups)
    visited = [False] * n
    clusters: list[list[int]] = []

    def _edge_dist(a: dict, b: dict) -> float:
        gx = max(0, max(a["x0"], b["x0"]) - min(a["x1"], b["x1"]))
        gy = max(0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
        return math.hypot(gx, gy)

    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        comp: list[int] = []
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nxt in range(n):
                if not visited[nxt] and _edge_dist(groups[cur], groups[nxt]) <= max_gap:
                    visited[nxt] = True
                    queue.append(nxt)
        clusters.append(comp)

    if len(clusters) <= 1:
        return groups

    largest = max(clusters, key=len)
    if len(largest) < 0.50 * n:
        return groups

    keep_indices: set[int] = set()
    for cl in clusters:
        if cl is largest or len(cl) >= 0.40 * len(largest):
            keep_indices.update(cl)
    return [groups[i] for i in sorted(keep_indices)]


def _estimate_line_slope(groups: list[dict], ref_height: float) -> float:
    """Estimate overall handwriting slant angle (radians) from adjacent symbol pairs."""
    angles: list[float] = []
    centers = [(0.5 * (g["x0"] + g["x1"]), 0.5 * (g["y0"] + g["y1"])) for g in groups]

    for i, (cx_i, cy_i) in enumerate(centers):
        best_j = None
        best_dx = float("inf")
        for j, (cx_j, cy_j) in enumerate(centers):
            if i == j:
                continue
            dx = cx_j - cx_i
            dy = cy_j - cy_i
            if 0.0 < dx < 3.0 * ref_height and abs(dy) < 0.9 * ref_height:
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            cx_j, cy_j = centers[best_j]
            angles.append(math.atan2(cy_j - cy_i, cx_j - cx_i))

    if len(angles) < 3:
        return 0.0
    return float(np.clip(np.median(angles), -0.38, 0.38))


def segment_expression(
    image_bytes: bytes,
    source_mode: str = "auto",
    crop_box: tuple[float, float, float, float] | None = None,
) -> tuple[list[SegmentedSymbol], tuple[int, int], tuple[int, int], tuple[int, int, int, int]]:
    """Segment a handwritten math image into line-ordered 32x32 symbol tiles.

    Returns:
        (symbols_reading_order, cropped_size_wh, full_size_wh, crop_rect_px_xywh)
    """
    ink, binary, full_size, crop_rect_px, effective_mode = extract_ink_image(
        image_bytes, source_mode=source_mode, crop_box=crop_box
    )
    img_h, img_w = binary.shape[:2]

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return [], (img_w, img_h), full_size, crop_rect_px

    # Filter dust specks while keeping small dots (like the dots of ÷)
    min_area = min(20, max(6, int((img_w * img_h) * 0.000012)))
    groups: list[dict] = []
    border_exclusions: list[tuple[int, int, int, int]] = []
    auto_photo_clutter_filter = effective_mode == "photo" and crop_box is None

    for comp_id in range(1, num_labels):
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])

        if area < min_area or max(w, h) < 4:
            continue
        # Reject full-frame border artifacts in photos
        if w > img_w * 0.95 and h > img_h * 0.95:
            continue
        # In uncropped photos, drop objects touching the outer 4px frame edge (pens, desk edges)
        if auto_photo_clutter_filter and (x <= 4 or y <= 4 or (x + w) >= img_w - 4 or (y + h) >= img_h - 4):
            if max(w, h) >= 24:
                border_exclusions.append((x - 18, y - 18, x + w + 18, y + h + 18))
            continue

        groups.append(
            {
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h,
                "ids": [comp_id],
            }
        )

    if auto_photo_clutter_filter and border_exclusions and groups:
        groups = [
            g for g in groups
            if not any(
                ex0 <= 0.5 * (g["x0"] + g["x1"]) <= ex2 and ey0 <= 0.5 * (g["y0"] + g["y1"]) <= ey2
                for (ex0, ey0, ex2, ey2) in border_exclusions
            )
        ]

    if not groups:
        return [], (img_w, img_h), full_size, crop_rect_px

    # Reference character height = median height of the larger half of components
    heights = sorted(g["y1"] - g["y0"] for g in groups)
    ref_height = float(np.median(heights[len(heights) // 2 :])) if heights else 32.0
    ref_height = max(ref_height, 16.0)

    # Drop giant non-symbol objects in uncropped photos (e.g., ruler/pen inside frame)
    if auto_photo_clutter_filter:
        groups = [
            g for g in groups
            if (g["x1"] - g["x0"]) <= 4.5 * ref_height and (g["y1"] - g["y0"]) <= 4.5 * ref_height
        ]
        if not groups:
            return [], (img_w, img_h), full_size, crop_rect_px
        heights = sorted(g["y1"] - g["y0"] for g in groups)
        ref_height = max(16.0, float(np.median(heights[len(heights) // 2 :])))

    # Iteratively merge multi-stroke groups until no more pairs satisfy merge rules
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(groups):
            j = i + 1
            while j < len(groups):
                if _should_merge_groups(groups[i], groups[j], ref_height):
                    ga, gb = groups[i], groups[j]
                    groups[i] = {
                        "x0": min(ga["x0"], gb["x0"]),
                        "y0": min(ga["y0"], gb["y0"]),
                        "x1": max(ga["x1"], gb["x1"]),
                        "y1": max(ga["y1"], gb["y1"]),
                        "ids": ga["ids"] + gb["ids"],
                    }
                    groups.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1

    # Drop tiny isolated specks AFTER multi-stroke merging
    min_dim_after_merge = max(6.0, 0.20 * ref_height)
    groups = [
        g for g in groups
        if max(g["x1"] - g["x0"], g["y1"] - g["y0"]) >= min_dim_after_merge
    ]
    if not groups:
        return [], (img_w, img_h), full_size, crop_rect_px

    if auto_photo_clutter_filter:
        groups = _filter_distant_stray_clusters(groups, ref_height)

    # Tilt-aware deskew & multi-line row clustering
    theta = _estimate_line_slope(groups, ref_height)
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    piv_x, piv_y = img_w / 2.0, img_h / 2.0

    for g in groups:
        w = g["x1"] - g["x0"]
        h = g["y1"] - g["y0"]
        cx = 0.5 * (g["x0"] + g["x1"])
        cy = 0.5 * (g["y0"] + g["y1"])
        rx, ry = cx - piv_x, cy - piv_y
        dx = piv_x + rx * cos_t - ry * sin_t
        dy = piv_y + rx * sin_t + ry * cos_t
        g["dx"] = dx
        g["dy"] = dy
        g["deskew_rect"] = (dx - w / 2.0, dy - h / 2.0, dx + w / 2.0, dy + h / 2.0)

    # 1D gap splitting along deskewed Y into reading lines
    by_y = sorted(groups, key=lambda g: g["dy"])
    lines: list[list[dict]] = [[by_y[0]]]
    line_gap_thresh = 1.20 * ref_height
    for g in by_y[1:]:
        if (g["dy"] - lines[-1][-1]["dy"]) > line_gap_thresh:
            lines.append([g])
        else:
            lines[-1].append(g)

    # Sort lines top-to-bottom by mean dy, and symbols left-to-right by deskewed dx
    lines.sort(key=lambda ln: float(np.mean([g["dy"] for g in ln])))

    tilt_deg = math.degrees(theta)
    symbols: list[SegmentedSymbol] = []
    seq_idx = 0
    for line_idx, line_groups in enumerate(lines):
        line_groups.sort(key=lambda g: g["dx"])
        for g in line_groups:
            x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
            sub_labels = labels[y0:y1, x0:x1]
            mask = np.isin(sub_labels, g["ids"])
            raw_crop = np.where(mask, ink[y0:y1, x0:x1], 0).astype(np.uint8)
            if abs(tilt_deg) >= 3.0:
                pad = max(raw_crop.shape)
                padded = cv2.copyMakeBorder(raw_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                ph, pw = padded.shape
                rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), tilt_deg, 1.0)
                crop_for_norm = cv2.warpAffine(padded, rot_m, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)
            else:
                crop_for_norm = raw_crop
            norm = normalize_symbol_crop(crop_for_norm, normalize_stroke=True)
            symbols.append(
                SegmentedSymbol(
                    index=seq_idx,
                    bbox=(x0, y0, x1 - x0, y1 - y0),
                    normalized_crop=norm,
                    raw_crop=raw_crop,
                    line_index=line_idx,
                    deskew_rect=g["deskew_rect"],
                )
            )
            seq_idx += 1

    return symbols, (img_w, img_h), full_size, crop_rect_px

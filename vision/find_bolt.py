"""Find bolts on the orange inspection sheet.

The sheet is strongly saturated orange; a bolt (silver, blue, or taped) is not.
We mask away orange by HUE (brightness and saturation vary a lot across the
sheet because of the arm's shadow and glare; hue barely does), then keep
bolt-sized blobs and describe each with a rotated rectangle.

All coordinates are pixels in the train-cam crop (480x480) taken at home-pose.
"""
import sys

import cv2
import numpy as np

# Blob area limits in crop pixels. A small hex bolt is ~1000 px, a long socket
# bolt ~4500 px. A hand or arm is far bigger, specks are far smaller.
MIN_AREA = 250
MAX_AREA = 15000
# Shiny bolts reflect the orange sheet, so a small bolt can split into pieces
# (13 Nov 20:23: head and shaft came out as two blobs of 278 + 156 px). Pieces
# closer than this many pixels (~10 mm) are treated as one object.
GROUP_PX = 21


# A shiny bolt mirrors the orange sheet, so parts of it have an orange HUE and
# used to be erased as "sheet" (14 Nov, darker light: half of each bolt went
# missing and thin bolts broke into pieces). The reflection is duller AND
# darker than the sheet right around it, so compare each pixel with the local
# sheet colour as well. Shadows (darker but just as saturated) and glare
# (duller but brighter) still count as sheet.
DULL_S = 40      # this much less saturated than the surrounding sheet ...
DULL_V = 10      # ... and this much darker -> bolt, even if its hue is orange


def bolt_mask(bgr):
    """255 where the pixel is NOT orange sheet (bolt, tape, hand...)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    orange = ((h <= 30) | (h >= 170)) & (s >= 70)
    small = cv2.resize(hsv, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = min(41, (min(small.shape[:2]) - 1) // 2 * 2 + 1)
    size = (bgr.shape[1], bgr.shape[0])
    s_bg = cv2.resize(cv2.medianBlur(small[..., 1], k), size).astype(np.int16)
    v_bg = cv2.resize(cv2.medianBlur(small[..., 2], k), size).astype(np.int16)
    dull = (s.astype(np.int16) < s_bg - DULL_S) & (v.astype(np.int16) < v_bg - DULL_V)
    mask = np.where(orange & ~dull, 0, 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask


def _describe(c, shape):
    (cx, cy), (w, hh), ang = cv2.minAreaRect(c)
    if w < hh:  # make `ang` the direction of the LONG axis
        ang += 90.0
    ang = ((ang + 90.0) % 180.0) - 90.0  # wrap to [-90, 90)
    xs, ys = c[:, 0, 0], c[:, 0, 1]
    return {
        "cx": float(cx), "cy": float(cy),
        "length_px": float(max(w, hh)), "width_px": float(min(w, hh)),
        "angle_deg": float(ang), "area": float(cv2.contourArea(c)),
        "touches_edge": bool(xs.min() <= 2 or ys.min() <= 2
                             or xs.max() >= shape[1] - 3
                             or ys.max() >= shape[0] - 3),
        "contour": c,
    }


def group_mask(mask, group_px=GROUP_PX):
    """Label map where nearby pieces share one label (0 = background)."""
    grown = cv2.dilate(mask, np.ones((group_px, group_px), np.uint8))
    n, labels = cv2.connectedComponents(grown)
    labels[mask == 0] = 0
    return n, labels


def find_bolts(bgr, min_area=MIN_AREA, max_area=MAX_AREA):
    """Return (bolts sorted largest first, oversized blobs, mask).

    Nearby pieces are merged into one object (see GROUP_PX); its outline is the
    convex hull of the pieces. Oversized blobs are reported separately so the
    caller can tell "a hand is in the way" from "no bolt".
    """
    mask = bolt_mask(bgr)
    n, labels = group_mask(mask)
    bolts, big = [], []
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        a = float(xs.size)
        if a < min_area:
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        c = cv2.convexHull(pts)
        d = _describe(c, bgr.shape)
        d["area"] = a
        (big if a > max_area else bolts).append(d)
    bolts.sort(key=lambda b: -b["area"])
    return bolts, big, mask


def find_bolt(bgr, min_area=MIN_AREA):
    """The single largest bolt (or None) and the mask."""
    bolts, _, mask = find_bolts(bgr, min_area=min_area)
    return (bolts[0] if bolts else None), mask


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    bolts, big, _ = find_bolts(img)
    if big:
        print(f"{len(big)} oversized blob(s) - hand or arm in view?")
    if not bolts:
        print("no bolt found")
        sys.exit(1)
    for b in bolts:
        print({k: (round(v, 1) if isinstance(v, float) else v)
               for k, v in b.items() if k != "contour"})
    if len(sys.argv) > 2:
        out = img.copy()
        for b in bolts:
            cv2.drawContours(out, [b["contour"]], -1, (0, 255, 0), 2)
            cv2.circle(out, (int(b["cx"]), int(b["cy"])), 5, (255, 0, 0), -1)
        cv2.imwrite(sys.argv[2], out)

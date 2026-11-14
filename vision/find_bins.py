"""Find the coloured bins (and calibration markers) in the OVERHEAD camera image.

The overhead webcam sees the whole table. Bins are lined with coloured paper:
green = good, blue = reject. We find each lining by hue, take the centre of its
outline, and convert that pixel to arm coordinates with a map fitted once from
markers on the orange sheet (see `sort_loop.py calibrate-overhead`).

Colours measured 14 Nov 11:48 (OpenCV HSV, H 0-180):
    green lining  H 81  S 198      blue lining  H 106  S 122
    orange sheet  H 4   S 115      white table  S 9
"""
import cv2
import numpy as np

BIN_HUES = {"good": (65, 95), "reject": (98, 125)}     # green, blue
BIN_MIN_SAT = 80
BIN_MIN_AREA = 4000        # px; a bin lining is ~25000 px, blue tape scraps are < 1500
SHEET_HINT = (273, 270)    # where the orange inspection sheet sits in the overhead image


def _blobs(mask, min_area):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cs if cv2.contourArea(c) >= min_area]


def find_bins(bgr):
    """{'good': (u, v, area, cut_off), 'reject': ...} for each lining that is visible.

    The centre is the middle of the lining's rotated bounding box, so an arm or
    a few bolts covering part of it barely move the answer.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    out = {}
    for name, (lo, hi) in BIN_HUES.items():
        m = ((h >= lo) & (h <= hi) & (s >= BIN_MIN_SAT) & (v >= 60)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cs = _blobs(m, BIN_MIN_AREA)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        (cx, cy), _, _ = cv2.minAreaRect(cv2.convexHull(c))
        x, y, w, hh = cv2.boundingRect(c)
        cut = x <= 1 or y <= 1 or x + w >= bgr.shape[1] - 1 or y + hh >= bgr.shape[0] - 1
        out[name] = (float(cx), float(cy), float(cv2.contourArea(c)), bool(cut))
    return out


def find_sheet_markers(bgr, hue=(98, 130), min_area=40, max_area=1500):
    """Centres (u, v) of blue tape squares lying ON the orange sheet."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    orange = (((h <= 20) | (h >= 170)) & (s >= 95) & (v >= 150)).astype(np.uint8) * 255   # not cardboard
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs = _blobs(orange, 5000)
    if not cs:
        return [], None
    sheet = max(cs, key=lambda c: cv2.pointPolygonTest(c, SHEET_HINT, True))   # the one holding the hint
    inside = np.zeros(h.shape, np.uint8)
    cv2.drawContours(inside, [cv2.convexHull(sheet)], -1, 255, -1)
    inside = cv2.erode(inside, np.ones((7, 7), np.uint8))
    blue = ((h >= hue[0]) & (h <= hue[1]) & (s >= 60)).astype(np.uint8) * 255
    blue = cv2.bitwise_and(blue, inside)
    pts = []
    for c in _blobs(cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), min_area):
        if cv2.contourArea(c) <= max_area:
            m = cv2.moments(c)
            pts.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return pts, sheet


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1])
    print("bins:", find_bins(img))
    print("markers:", find_sheet_markers(img)[0])

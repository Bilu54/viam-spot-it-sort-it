"""Locate -> align -> inspect.

Turn "a bolt somewhere on the sheet, at any angle" into one standard view,
so the anomaly model only has to learn what a bolt looks like, not where it is:

  1. rotate the image so the bolt's long axis is horizontal,
  2. flip so the head (the wider end) is always on the right,
  3. cut a fixed-size square centred on the bolt,
  4. repaint every orange-sheet pixel one flat orange, removing the arm's
     shadow and the glare gradient, which otherwise look like "anomalies",
  5. resize to the model's input size.

The same function must be used for training images and for live scoring.
"""
import cv2
import numpy as np

from find_bolt import bolt_mask

CANVAS_PX = 240      # square cut around the bolt, in crop pixels (bolts are <=165 px long)
OUT_PX = 256         # model input size (image_size=256 at training)
FLAT_ORANGE_BGR = (40, 105, 200)


def align_bolt(bgr, bolt, canvas_px=CANVAS_PX, out_px=OUT_PX):
    cx, cy, ang = bolt["cx"], bolt["cy"], bolt["angle_deg"]

    # 1. rotate about the bolt centre so its long axis is horizontal.
    #    cv2 angles are counter-clockwise for positive values with y pointing
    #    down, so rotating by `ang` undoes the bolt's tilt.
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    # 2/3. shift so the bolt centre lands in the middle of the canvas.
    rot[0, 2] += canvas_px / 2 - cx
    rot[1, 2] += canvas_px / 2 - cy
    img = cv2.warpAffine(bgr, rot, (canvas_px, canvas_px),
                         flags=cv2.INTER_LINEAR,
                         borderValue=FLAT_ORANGE_BGR)

    # 4. flatten the background.
    mask = bolt_mask(img)
    # keep only the blob at the centre (drops neighbours that slid into view)
    n, labels = cv2.connectedComponents(mask)
    if n > 1:
        centre_label = labels[canvas_px // 2, canvas_px // 2]
        if centre_label == 0:  # centre pixel is background: take nearest blob
            ys, xs = np.nonzero(labels)
            d = (ys - canvas_px // 2) ** 2 + (xs - canvas_px // 2) ** 2
            centre_label = labels[ys[d.argmin()], xs[d.argmin()]]
        mask = np.where(labels == centre_label, 255, 0).astype(np.uint8)
    flat = np.empty_like(img)
    flat[:] = FLAT_ORANGE_BGR
    img = np.where(mask[..., None] > 0, img, flat)

    # 2 (cont). head on the right: compare how much bolt is in each half.
    # The head is the WIDER end, so compare the outer 35% of each side.
    cols = (mask > 0).sum(axis=0)
    nz = np.nonzero(cols)[0]
    if nz.size > 1:
        lo, hi = int(nz.min()), int(nz.max())
        k = max(1, int(0.35 * (hi - lo)))
        left_w = cols[lo:lo + k].mean()
        right_w = cols[hi - k + 1:hi + 1].mean()
        if left_w > right_w:
            img = cv2.flip(img, 1)

    # 5. model input size.
    return cv2.resize(img, (out_px, out_px), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    import sys
    from find_bolt import find_bolts
    src = cv2.imread(sys.argv[1])
    bolts, _, _ = find_bolts(src)
    if not bolts:
        sys.exit("no bolt")
    cv2.imwrite(sys.argv[2], align_bolt(src, bolts[0]))

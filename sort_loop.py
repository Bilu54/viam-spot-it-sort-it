#!/usr/bin/env python3
"""Spot it, sort it - Viam x Intel Robot Hackathon, Track 3 (armfarm10).

One cycle per bolt:
    home -> see bolt -> score (anomaly model) -> decide -> LOG -> pick -> bin -> home

Modes
    python sort_loop.py run [--items 6]               the judged run (model v2, aligned crops)
    python sort_loop.py score                         score whatever is on the sheet, no motion
    python sort_loop.py capture --label normal        save aligned training crops, no motion
    python sort_loop.py home                          send the arm home
    python sort_loop.py calibrate                     robot-held teach points -> new pixel map
    python sort_loop.py check                         hover over a bolt without grabbing
    python sort_loop.py laytest [--theta 0]           step through the lay-down move, no bolt
    python sort_loop.py calibrate-overhead            overhead camera -> arm coordinates (tape markers)
    python sort_loop.py bins [--go]                   show where the bins are; --go hovers over each
    python sort_loop.py run --find-bins               good/reject bins located by the overhead camera

Needs env vars VIAM_API_KEY and VIAM_API_KEY_ID (machine's CONNECT tab).
"""
import argparse
import asyncio
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.gripper import Gripper
from viam.components.switch import Switch
from viam.media.video import CameraMimeType, ViamImage
from viam.proto.common import Pose
from viam.robot.client import RobotClient
from viam.services.vision import VisionClient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vision"))
from align import align_bolt  # noqa: E402
from find_bolt import find_bolts  # noqa: E402
from find_bins import find_bins, find_sheet_markers  # noqa: E402

# ----------------------------------------------------------------- settings --
ADDRESS = os.environ.get("VIAM_ADDRESS", "armfarm10-main.310sld03v2.viam.cloud")

CAM = "train-cam"          # wrist camera cropped to the orange sheet, valid at home-pose only
VISION = "anomaly"         # viam-labs:anomalib:vision on ov-anomaly (Arc GPU, f32)
HOME, DROPS = "home-pose", {"good": "drop-good", "reject": "drop-reject", "hold": "drop-hold"}
BIN_COLOUR = {"good": "green", "reject": "blue", "hold": "light orange"}   # bin linings, 14 Nov

# Decision thresholds on the anomaly score (0 = normal, 1 = anomalous).
# Measured 13 Nov 19:35, model v3 (aligned, afternoon + evening light), lying bolts:
#   good  0.39 0.45 0.55 0.60 0.67   |   taped 0.73 0.94 1.00 1.00
# (v2 at 17:22: good 0.10-0.49, taped 0.74-1.00)
THRESH_GOOD = 0.69         # score below this  -> good bin
THRESH_BAD = 0.73          # score at/above    -> reject bin; in between -> hold
# Model v3 (back on it 14 Nov 14:03). v3 today: good 0.39-0.64, taped 0.85-0.99; yesterday: good
# 0.39-0.67, taped 0.73-1.00. v4 was dropped: by 14:00 its ranges crossed (good 0.66, taped 0.57).

# Scattered bolts: pick the most isolated one first, and when a neighbour is
# close, open the fingers only as wide as needed so they don't clip it.
MM_PER_PX = 0.52             # train-cam scale at home (robot-held calibration)
CROWDED_MM = 60.0            # a neighbour closer than this -> partial opening
OPEN_MARGIN_MM = 30.0        # finger opening = bolt width + this
GRIP_STEPS_PER_MM = 10.0     # gripper pos 0..840 ~ 0..84 mm

# A bolt standing on its head looks nearly round from above (lying bolts are
# >= ~2.2 long-to-wide). Its shaft is hidden from the top camera, so the model
# cannot inspect it: send it to hold for a human instead of guessing.
STANDING_RATIO = 1.6
# Second signal: a small standing bolt can still look elongated from above
# (leaning, or seen slightly from the side - 13 Nov 20:25, ratio 3.0). Lying
# bolts read at most ~22 mm tall, so >= 24 mm from depth means standing.
# Only small blobs are checked, so big lying bolts keep their ~0.3 s latency.
STANDING_H_MM = 24.0
SMALL_AREA_PX = 1500

# Pick geometry (arm base frame, mm). Wrist flange heights, gripper pointing down.
Z_HOVER = 290.0
# Paper tests at x 465 y 20, 13 Nov:
#   fingers OPEN   -> tips touch the sheet at z ~163
#   fingers CLOSED -> tips touch the sheet at z ~172
# The UFactory gripper is a linkage: fingertips swing ~9 mm DOWN as they close.
# Picking at 165-167 (open tips just above the sheet) drove the closing fingers
# into the sheet. At 175 the open tips are ~12 mm up and, closed on a 6-12 mm
# bolt, end ~2-4 mm above the sheet - low on the bolt, clear of the sheet.
Z_PICK = 175.0            # lowest pick (lying bolts); taller items pick higher, see pick_z()
Z_CLOSED_TOUCH = 172.0    # wrist z at which CLOSED fingertips touch the sheet
GRIP_FROM_TOP = 15.0      # close the fingers this far below the item's top
Z_PICK_MAX = 260.0

# train-cam is a crop of cam; its top-left corner in cam's 1280x720 frame.
CROP_X0, CROP_Y0 = 425, 128
GRIP_MISS_POS = 20         # gripper reports 0 (shut) .. 840 (open); below this = nothing held
                           # (~10 units per mm of opening; a 5 mm bolt reads ~50)
MAX_PICK_TRIES = 3

# End of run: after the expected count, keep sorting until the sheet has been
# empty this long. Caps stop it looping on a bolt it cannot pick.
EMPTY_CONFIRM_S = 3.0
EXTRA_ITEMS_MAX = 4          # at most this many re-scan items beyond --items
RUN_TIME_LIMIT_S = 290.0     # judged run is 5 min; stop starting new items after this

# Item arrival: a bolt must sit still for this many frames before we act.
STABLE_FRAMES = 2
STABLE_PX = 6.0
STABLE_DEG = 6.0

# Limits per model version, so switching the model on the machine can never
# leave the wrong limits in force. Read from the machine at start-up.
MODEL_LIMITS = {"3": (0.69, 0.73),      # v3: good 0.39-0.67, taped 0.73-1.00
                "4": (0.59, 0.61),      # v4: good 0.33-0.66, taped 0.44-0.92 (they cross)
                "4loose": (0.69, 0.73), # v4, never rejecting a good bolt; misses subtle tape
                "both": (0.68, 0.72)}   # average of v3 and v4 - set from paired scores
VISION_V4 = "anomaly-v4"                # second vision service, model v4 (with `anomaly` on v3)


def use_limits_for(version):
    """Set the limits for the model version named on the command line."""
    global THRESH_GOOD, THRESH_BAD
    THRESH_GOOD, THRESH_BAD = MODEL_LIMITS[version]
    print(f"limits '{version}': good < {THRESH_GOOD} <= hold < {THRESH_BAD} <= reject   "
          + ("(v3 and v4 both loaded; score = their average)" if version == "both"
             else f"(the machine must have model v{version[0]} loaded)"))


CAL = json.loads((ROOT / "calibration" / "pixel_to_world.json").read_text())
PICK = json.loads((ROOT / "calibration" / "pick_params.json").read_text())
A = np.array(CAL["A"])                      # [u, v, 1] @ A -> [x_mm, y_mm]
XY_OFFSET = np.array(PICK["xy_offset_mm"])  # correction found by test pick


# ------------------------------------------------------------------ helpers --
def now():
    return time.time()


def iso(t):
    return datetime.fromtimestamp(t).isoformat(timespec="milliseconds")


def pixel_to_world(u, v):
    x, y = np.array([u, v, 1.0]) @ A + XY_OFFSET
    return float(x), float(y)


def gripper_theta(image_angle_deg):
    """Wrist angle that makes the fingers close ACROSS the bolt.

    Found by test: theta = image angle - 90, wrapped to [-90, 90) so the wrist
    never turns more than 90 degrees (the gripper is symmetric).
    """
    t = image_angle_deg - 90.0
    while t < -90.0:
        t += 180.0
    while t >= 90.0:
        t -= 180.0
    return t


def clearance_px(bolt, others):
    """Smallest gap in pixels between this bolt's outline and any other blob."""
    if not others:
        return float("inf")
    pts = bolt["contour"].reshape(-1, 2).astype(np.float32)
    best = float("inf")
    for o in others:
        c = o["contour"]
        for x, y in pts[:: max(1, len(pts) // 60)]:          # sample the outline
            d = -cv2.pointPolygonTest(c, (float(x), float(y)), True)
            best = min(best, max(d, 0.0))
    return best


# Shape alone cannot tell a standing bolt from a short stubby one lying down
# (14 Nov 12:56: a short hex bolt, ratio ~1.7, was taken for standing; the
# wider mask from this morning made short bolts look rounder). So:
#   ratio < ROUND_RATIO           -> standing (seen end-on, nearly round)
#   ratio < STUBBY_RATIO          -> ask the depth camera: tall = standing
#   otherwise                     -> lying
ROUND_RATIO = 1.3
STUBBY_RATIO = 2.0
STANDING_TALL_MM = 30.0     # lying bolts read up to ~25 mm (thick head); standing ones 40+


def ratio_of(bolt):
    return bolt["length_px"] / max(bolt["width_px"], 1.0)


def is_standing(bolt):
    """Might be standing, judged by shape only - used to leave such bolts for last."""
    return ratio_of(bolt) < STUBBY_RATIO


DEFER_PX = 30.0     # a bolt within this of a remembered standing position is that bolt


def choose_bolt(bolts, big, defer=()):
    """Lying bolts first (most isolated, ties: larger); standing bolts last.

    Standing bolts are laid down with a tilted gripper, which needs a clear
    sheet (14 Nov 11:20: laying one down among others knocked them). `defer`
    holds positions of bolts found to be standing by depth. Adds 'clear_mm' and
    'last_resort' (True when only standing bolts are left).
    """
    cands = [b for b in bolts if not b["touches_edge"]]
    if not cands:
        return None
    for b in cands:
        others = [o for o in bolts + big if o is not b]
        b["clear_mm"] = clearance_px(b, others) * MM_PER_PX
        b["later"] = is_standing(b) or any(
            abs(b["cx"] - u) < DEFER_PX and abs(b["cy"] - v) < DEFER_PX for u, v in defer)
    # Order: long lying bolts first, then stubby ones, then anything already
    # found to be standing, and the roundest shapes (standing, seen end-on) last.
    def rank(b):
        if not b["later"]:
            return 3
        if any(abs(b["cx"] - u) < DEFER_PX and abs(b["cy"] - v) < DEFER_PX for u, v in defer):
            return 0                                   # depth already said: standing
        return 2 if ratio_of(b) >= 1.5 else 1
    best = max(cands, key=lambda b: (rank(b), min(b["clear_mm"], 200.0), b["area"]))
    best["last_resort"] = best["later"]
    return best


def decide(score):
    if score < THRESH_GOOD:
        return "good"
    if score >= THRESH_BAD:
        return "reject"
    return "hold"


def decision_confidence(decision, score):
    """How sure we are of the decision, 0..1, for the judges' log."""
    if decision == "good":
        return 1.0 - score
    if decision == "reject":
        return score
    # hold: we are confident only that it is ambiguous
    mid = (THRESH_GOOD + THRESH_BAD) / 2
    half = (THRESH_BAD - THRESH_GOOD) / 2
    return 1.0 - abs(score - mid) / half


def pick_z(height_mm):
    """Wrist z that closes the fingertips GRIP_FROM_TOP below the item's top.

    Closed tips sit (z - Z_CLOSED_TOUCH) above the sheet, so for an item of
    height h we want z = Z_CLOSED_TOUCH + (h - GRIP_FROM_TOP), never lower than
    Z_PICK (the measured safe height for lying bolts). A tall standing bolt is
    then gripped near its top, and the gripper's palm never comes down on it.
    """
    if height_mm is None:
        return Z_PICK
    z = Z_CLOSED_TOUCH + max(2.0, height_mm - GRIP_FROM_TOP)
    return float(min(max(z, Z_PICK), Z_PICK_MAX))


# Standing bolts: the shiny tip of a small standing bolt often gives NO depth
# reading (13 Nov 20:15: a standing bolt read 6 mm). So never trust a low
# reading for a standing bolt - pick top-down instead: try high first, and on a
# miss come lower. A tall bolt is caught high (palm never lands on it); a short
# one is missed harmlessly high, then caught lower.
STANDING_MIN_H = 15.0
STANDING_LEVELS = [205.0, 188.0, Z_PICK]   # closed tips ~33, ~16, ~3 mm above the sheet


def standing_levels(height_mm):
    if height_mm is not None and height_mm >= STANDING_MIN_H:
        z = pick_z(height_mm)
        return [z] + [l for l in STANDING_LEVELS if l < z - 8]
    return list(STANDING_LEVELS)


def decode_depth(named_img):
    """Viam raw depth (image/vnd.viam.dep) -> HxW uint16 array in mm."""
    d = named_img.data
    w = int.from_bytes(d[8:16], "big")
    h = int.from_bytes(d[16:24], "big")
    return np.frombuffer(d[24:24 + 2 * w * h], dtype=">u2").reshape(h, w).astype(np.float32)


def down_pose(x, y, z, theta):
    return Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=theta)


# Standing bolts, day 2: instead of sending them to hold unseen, lay them down
# on a free part of the sheet and let the normal loop inspect the shaft.
# The bolt is held by its tip, pointing down. We tilt the gripper so the bolt
# leans LAY_TILT_DEG from vertical with its lower end just above the sheet,
# open the fingers a little, and it falls flat.
TOOL_LEN = Z_CLOSED_TOUCH   # wrist -> closed fingertips (the sheet is at z ~ 0)
LAY_TILT_DEG = 55.0         # lean from vertical; the tool points away from the arm base (+x)
LAY_THETA = 0.0             # finger roll in the tilted pose - set from `laytest`
LAY_CLEAR_MM = 15.0         # bolt's lower end this far above the sheet at release
LAY_APPROACH_MM = 70.0      # come in this much higher first, then straight down
LAY_OPEN_STEPS = 200        # open only ~20 mm so a finger cannot swing into the sheet
LAY_MIN_FREE_MM = 35.0      # need an empty circle this big to lay a bolt down
LAY_MAX_PER_RUN = 4
LAY_MAX_V = 270             # lay down only in image rows above this (far half of the sheet)


def tilt_pose(px, py, pz, reach, tilt_deg=LAY_TILT_DEG, theta=LAY_THETA):
    """Wrist pose that puts the point `reach` mm along the tool axis at (px, py, pz)."""
    t = np.radians(tilt_deg)
    dx, dz = float(np.sin(t)), float(-np.cos(t))
    return Pose(x=px - reach * dx, y=py, z=pz - reach * dz, o_x=dx, o_y=0, o_z=dz, theta=theta)


def free_spot(frame):
    """Emptiest place on the sheet: (u, v, radius_mm of the empty circle around it)."""
    _, _, mask = find_bolts(frame)
    free = (mask == 0).astype(np.uint8)
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = 0     # sheet edges count as occupied
    free[LAY_MAX_V:, :] = 0      # rows nearer the arm base: the tilted wrist has no room there
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    v, u = np.unravel_index(int(dist.argmax()), dist.shape)
    return float(u), float(v), float(dist[v, u]) * MM_PER_PX


# Movable bins (14 Nov): the overhead camera finds the green (good) and blue
# (reject) linings; the hold bin stays at its saved pose. Any doubt - bin not
# seen, out of reach, planner refuses - falls back to the saved pose.
OVERHEAD_CAM = "overview-cam"
OVERHEAD_CAL = ROOT / "calibration" / "overhead_to_world.json"
Z_DROP = 300.0                 # wrist height over a located bin (fingertips ~13 cm above the table)
REACH_MM = (230.0, 620.0)      # distance from the arm base the drop point may be
Y_MIN_MM = -365.0              # the workcell's side wall: at y -410 the planner refused (14 Nov 12:18)
AIM_SHIFT_MAX = 80.0           # the drop point may move this far from a bin's centre to stay reachable
DEPTH_CHECK_SMALL = False      # depth read cost 1-3 s per small bolt (14 Nov 11:52); thick standing
                               # bolts are found by shape, thin ones were unreliable anyway


def fit_affine(src, dst):
    """Least-squares [u, v, 1] @ M -> [x, y]; returns (M, per-point error)."""
    S = np.hstack([np.asarray(src, float), np.ones((len(src), 1))])
    D = np.asarray(dst, float)
    M, *_ = np.linalg.lstsq(S, D, rcond=None)
    return M, np.linalg.norm(S @ M - D, axis=1)


def match_and_fit(px, world):
    """Pair overhead pixels with arm points (they arrive in different orders) and fit.

    Pairing: try every order with a simple flat (affine) fit, keeping only the
    orientation the camera really has - arm +x points left in the overhead
    image, arm +y points down - because a square of markers fits equally well
    rotated or mirrored. Final map: a homography, since the camera looks at the
    table at an angle (14 Nov: flat fit 6-8 mm off on the sheet, homography 0.5).
    Returns (H 3x3, per-marker error mm) or None.
    """
    from itertools import permutations
    best = None
    for perm in permutations(range(len(world))):
        M, err = fit_affine(px, [world[i] for i in perm])
        if not (M[0, 0] < -0.8 and M[1, 1] > 0.8 and abs(M[0, 1]) < 0.7 and abs(M[1, 0]) < 0.7):
            continue
        if best is None or err.max() < best[1]:
            best = (perm, err.max())
    if best is None:
        return None
    dst = np.array([world[i] for i in best[0]], np.float32)
    src = np.array(px, np.float32)
    H, _ = cv2.findHomography(src, dst, 0)
    err = np.array([np.linalg.norm(apply_h(H, u, v) - d) for (u, v), d in zip(src, dst)])
    return H, err


def apply_h(H, u, v):
    q = np.asarray(H) @ np.array([u, v, 1.0])
    return q[:2] / q[2]


def load_overhead_map():
    if not OVERHEAD_CAL.exists():
        return None
    return np.array(json.loads(OVERHEAD_CAL.read_text())["H"])


# ------------------------------------------------------------- the station --
class Station:
    def __init__(self, robot):
        self.robot = robot
        self.arm = Arm.from_robot(robot, "arm")
        self.gripper = Gripper.from_robot(robot, "gripper")
        self.cam = Camera.from_robot(robot, CAM)
        self.full_cam = Camera.from_robot(robot, "cam")   # RealSense colour + aligned depth
        self.vision = VisionClient.from_robot(robot, VISION)
        self.home_sw = Switch.from_robot(robot, HOME)
        self.drop_sw = {k: Switch.from_robot(robot, v) for k, v in DROPS.items()}
        self.depth_only = True
        self.vision2 = None          # second model, set by --model both
        self.last_pair = None
        self.overhead = Camera.from_robot(robot, OVERHEAD_CAM)
        self.overhead_map = load_overhead_map()
        self.last_depth_ms = None

    async def frame(self):
        imgs, _ = await self.cam.get_images()
        buf = np.frombuffer(imgs[0].data, np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    async def depth_frame(self):
        def pick(imgs):
            return next((i for i in imgs if "dep" in str(i.mime_type) or i.name == "depth"), None)
        if self.depth_only:
            try:
                imgs, _ = await self.full_cam.get_images(filter_source_names=["depth"])
                if pick(imgs) is not None:
                    return decode_depth(pick(imgs))
            except Exception:
                pass
            self.depth_only = False          # this camera does not filter; stop trying
        imgs, _ = await self.full_cam.get_images()
        return decode_depth(pick(imgs))

    async def wrist_full_frame(self):
        """Whole wrist-camera colour image (1280x720), not just the train-cam crop."""
        imgs, _ = await self.full_cam.get_images()
        col = next(i for i in imgs if "dep" not in str(i.mime_type) and i.name != "depth")
        return cv2.imdecode(np.frombuffer(col.data, np.uint8), cv2.IMREAD_COLOR)

    async def overhead_frame(self):
        imgs, _ = await self.overhead.get_images()
        return cv2.imdecode(np.frombuffer(imgs[0].data, np.uint8), cv2.IMREAD_COLOR)

    async def locate_bins(self):
        """{'good': (x, y), ...} in arm mm for every bin seen and reachable right now."""
        if self.overhead_map is None:
            return {}
        try:
            found = find_bins(await self.overhead_frame())
        except Exception as e:
            print(f"  (overhead camera unavailable: {e})")
            return {}
        out = {}
        for name, (u, v, _, cut) in found.items():
            cx, cy = apply_h(self.overhead_map, u, v)
            # Aim at the bin's centre, pulled back inside what the arm can reach.
            x, y = float(cx), max(float(cy), Y_MIN_MM)
            r = float(np.hypot(x, y))
            if r > REACH_MM[1]:
                x, y = x * REACH_MM[1] / r, y * REACH_MM[1] / r
            elif r < REACH_MM[0]:
                x, y = x * REACH_MM[0] / max(r, 1.0), y * REACH_MM[0] / max(r, 1.0)
            if np.hypot(x - cx, y - cy) > AIM_SHIFT_MAX:
                print(f"  ({BIN_COLOUR[name]} bin at x {cx:.0f} y {cy:.0f} is out of reach)")
                out[name] = None                     # seen, but cannot be reached
                continue
            if cut:
                print(f"  ({BIN_COLOUR[name]} bin is partly outside the overhead view - aim may be off)")
            out[name] = (x, y)
        return out

    async def bolt_height(self, bolt):
        """Item height above the sheet from RealSense depth, in mm (None if unavailable).

        At home the camera looks straight down, so height = depth of the sheet
        around the item - depth of the item's top. Depth is aligned to colour,
        so the bolt's contour (crop pixels) maps straight into the depth image.
        """
        try:
            # One depth-only frame: asking for colour + depth, three times in a
            # row, cost 3-5 s of latency (14 Nov). Falls back to the full read.
            t0 = now()
            frames = [await self.depth_frame()]
            self.last_depth_ms = int((now() - t0) * 1000)
            depth = np.stack(frames)               # N x H x W
            mask = np.zeros(frames[0].shape, np.uint8)
            c = bolt["contour"] + np.array([[[CROP_X0, CROP_Y0]]])
            cv2.drawContours(mask, [c], -1, 255, -1)
            # Slightly GROW the bolt region: colour/depth alignment is off by a few
            # pixels, and a standing bolt's top is tiny - shrinking it can miss it.
            obj = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
            near = cv2.dilate(mask, np.ones((21, 21), np.uint8))
            far = cv2.dilate(mask, np.ones((65, 65), np.uint8))
            ring = (far > 0) & (near == 0)
            top = depth[:, obj]
            table = depth[:, ring]
            top, table = top[top > 0], table[table > 0]
            if top.size < 5 or table.size < 50:
                return None
            # closest few % of the bolt = its top; median of the ring = the sheet
            h = float(np.median(table) - np.percentile(top, 3))
            return max(0.0, min(h, 150.0))
        except Exception as e:  # depth is a refinement; never block a pick on it
            print(f"  (depth unavailable: {e})")
            return None

    async def go_home(self):
        await self.home_sw.set_position(2)

    async def score(self, frame, bolt, aligned):
        """Anomaly score 0..1. With two models loaded (--model both): their average.

        v3 never misses tape but overreacts to some good bolts in today's light;
        v4 is calm on good bolts but misses subtle tape. Averaging lets each
        cover the other (14 Nov 14:35).
        """
        def val(cls):
            c = cls[0]
            return c.confidence if c.class_name == "anomalous" else 1.0 - c.confidence
        if not aligned:
            return val(await self.vision.get_classifications_from_camera(CAM, 1))
        ok, jpg = cv2.imencode(".jpg", align_bolt(frame, bolt))
        img = ViamImage(jpg.tobytes(), CameraMimeType.JPEG)
        if self.vision2 is None:
            self.last_pair = None
            return val(await self.vision.get_classifications(img, 1))
        a, b = await asyncio.gather(self.vision.get_classifications(img, 1),
                                    self.vision2.get_classifications(img, 1))
        self.last_pair = (val(a), val(b))
        return sum(self.last_pair) / 2

    async def wait_for_bolt(self, poll_s=0.15, quiet=False, timeout=None, defer=()):
        """Block until a bolt (the most isolated one, if several) sits still in view.

        Returns (frame, bolt, t_first_seen). t_first_seen is the first frame in
        which that bolt was seen - the judges' "item entering view". A hand or
        arm in view (an oversized blob) pauses everything.
        """
        t_first, prev, stable = None, None, 0
        last_msg = 0.0
        t_start = now()
        while True:
            if timeout is not None and now() - t_start > timeout:
                return None
            frame = await self.frame()
            bolts, big, _ = find_bolts(frame)
            if big and timeout is not None:
                t_start = now()          # a hand in view: don't call the sheet empty
            if big:
                t_first = None           # arm/hand still in view: the station is not looking yet
            elif bolts and t_first is None:
                t_first = now()
            b = None if big else choose_bolt(bolts, big, defer)
            if b is not None:
                if prev and (abs(b["cx"] - prev["cx"]) < STABLE_PX
                             and abs(b["cy"] - prev["cy"]) < STABLE_PX
                             and abs(b["angle_deg"] - prev["angle_deg"]) < STABLE_DEG):
                    stable += 1
                else:
                    stable = 0
                prev = b
                if stable >= STABLE_FRAMES - 1:
                    b["n_visible"] = len(bolts)
                    return frame, b, t_first or now()
            else:
                prev, stable = None, 0
                if not bolts:
                    t_first = None
            if not quiet and now() - last_msg > 5:
                why = ("hand/arm in view" if big else
                       ("bolt at crop edge" if bolts else "waiting for a bolt"))
                print(f"  ... {why}")
                last_msg = now()
            await asyncio.sleep(poll_s)

    async def pick(self, bolt, t_motion_box, z_pick=Z_PICK):
        """Pick the bolt seen from home. Returns gripper position (None if unknown)."""
        x, y = pixel_to_world(bolt["cx"], bolt["cy"])
        th = gripper_theta(bolt["angle_deg"])
        if t_motion_box[0] is None:
            t_motion_box[0] = now()       # first arm motion for this item
        if bolt.get("clear_mm", float("inf")) < CROWDED_MM:
            width_mm = bolt["width_px"] * MM_PER_PX
            steps = int(min(840, max(300, (width_mm + OPEN_MARGIN_MM) * GRIP_STEPS_PER_MM)))
            try:
                await self.gripper.do_command({"set": steps})
            except Exception as e:
                print(f"  (partial open failed, using full open: {e})")
        await self.arm.move_to_position(down_pose(x, y, Z_HOVER, th))
        await self.arm.move_to_position(down_pose(x, y, z_pick, th))
        await self.gripper.grab()
        res = await self.gripper.do_command({"get": True})
        await self.arm.move_to_position(down_pose(x, y, Z_HOVER, th))
        return res.get("pos")

    async def still_holding(self):
        try:
            pos = (await self.gripper.do_command({"get": True})).get("pos")
        except Exception:
            return True
        return pos is None or pos > GRIP_MISS_POS

    async def place(self, decision, bin_xy=None, unreachable=False):
        """Carry to the bin. Returns (still_held_at_the_bin, where_it_went).

        bin_xy: where the overhead camera saw the bin; None = use the saved pose.
        A bin that was seen but cannot be reached means the saved pose is empty
        table, so the bolt goes to the hold bin instead.
        """
        await self.go_home()
        where = None
        if unreachable:
            where = "hold"
        elif bin_xy is not None:
            try:
                await self.arm.move_to_position(down_pose(bin_xy[0], bin_xy[1], Z_DROP, 0.0))
                where = "located"
            except Exception as e:
                print(f"  (could not reach the located bin: {str(e)[:90]})")
                await self.go_home()
                where = "hold"
        if where == "hold":
            await self.drop_sw["hold"].set_position(2)
        elif where is None:
            await self.drop_sw[decision].set_position(2)
            where = "saved"
        held = await self.still_holding()
        await self.gripper.open()
        await self.go_home()
        return held, where

    async def lay_down(self, u, v, z_grip, pause=None, theta=LAY_THETA):
        """Lay the held (tip-gripped, hanging) bolt flat at pixel (u, v). False if it was lost."""
        x, y = pixel_to_world(u, v)
        below = max(5.0, z_grip - Z_CLOSED_TOUCH) + 5.0     # bolt length under the fingertips
        reach = TOOL_LEN + below
        bx = x + 12.0                                       # bolt ends up centred on (x, y)
        high = tilt_pose(bx, y, LAY_CLEAR_MM + LAY_APPROACH_MM, reach, theta=theta)
        low = tilt_pose(bx, y, LAY_CLEAR_MM, reach, theta=theta)
        await self.arm.move_to_position(high)
        if pause:
            await pause(f"tilted, high (wrist z {high.z:.0f}). Next: straight down to wrist z {low.z:.0f}")
        await self.arm.move_to_position(low)
        if pause:
            await pause("at release height. Next: fingers open ~20 mm")
        held = await self.still_holding() if pause is None else True
        try:
            pos = (await self.gripper.do_command({"get": True})).get("pos") or 0
            await self.gripper.do_command({"set": int(min(840, pos + LAY_OPEN_STEPS))})
        except Exception as e:
            print(f"  (partial open failed: {e})")
        await asyncio.sleep(0.4)
        if pause:
            await pause("opened. Next: straight back up, then home")
        await self.arm.move_to_position(high)     # a pose we already reached, so it always solves
        await self.go_home()
        await self.gripper.open()
        return held


# -------------------------------------------------------------------- modes --
async def mode_run(st, items, aligned, find=False):
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"run_{datetime.now():%Y%m%d_%H%M%S}.csv"
    cols = ["item", "decision", "confidence", "timestamp", "score", "height_mm", "pick_z",
            "decided_at", "first_motion_at", "latency_ms", "pick_tries", "result", "note"]
    f = path.open("w", newline="")
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    f.flush()
    print(f"log: {path}")
    print("bins: " + ", ".join(f"{k.upper()} = {v}" for k, v in BIN_COLOUR.items()))
    print(f"thresholds: good < {THRESH_GOOD} <= hold < {THRESH_BAD} <= reject"
          f"   model input: {'aligned crop' if aligned else 'raw crop'}")

    if find and st.overhead_map is None:
        print("--find-bins: no overhead calibration yet (run calibrate-overhead) - using saved poses")
        find = False
    if find:
        print("bins located by the overhead camera for every item (hold bin: saved pose)")
    await st.gripper.open()
    await st.go_home()
    t_run = now()
    n = 0
    lays = 0                 # lay-downs done this run
    just_laid = False        # the bolt we are about to see was standing a moment ago
    defer = []               # positions of standing bolts to leave until the lying ones are gone
    try:
        while True:
            rescan = n >= items
            if rescan:
                if n >= items + EXTRA_ITEMS_MAX:
                    print("\nre-scan cap reached - stopping")
                    break
                print(f"\n[final scan] checking the sheet ({EMPTY_CONFIRM_S:.0f} s) ...")
                found = await st.wait_for_bolt(quiet=True, timeout=EMPTY_CONFIRM_S, defer=defer)
                if found is None:
                    print("[final scan] sheet empty - done")
                    break
                print("[final scan] a bolt is still on the sheet - sorting it")
            else:
                print(f"\n[item {n + 1}] waiting at home ...")
                found = await st.wait_for_bolt(defer=defer)
            if now() - t_run > RUN_TIME_LIMIT_S:
                print("time limit reached - not starting another item")
                break
            n += 1
            frame, bolt, t_seen = found
            score = await st.score(frame, bolt, aligned)
            maybe = is_standing(bolt)                       # round or stubby from above
            standing = ratio_of(bolt) < ROUND_RATIO
            standing_by_depth = False
            # Long bolts are lying: no depth read (it costs 0.3-3 s). Round or
            # stubby shapes get one, and height decides. No reading at all ->
            # assume standing, because the top-down staged pick is safe either way.
            height = await st.bolt_height(bolt) if maybe else None
            if maybe and not standing and (height is None or height >= STANDING_TALL_MM):
                standing = standing_by_depth = True
            levels = standing_levels(height) if standing else [Z_PICK]
            zp = levels[0]

            # Standing, but lying bolts are still on the sheet: leave it for last.
            known = any(abs(bolt["cx"] - u) < DEFER_PX and abs(bolt["cy"] - v) < DEFER_PX
                        for u, v in defer)
            if standing and not known and bolt.get("n_visible", 1) > 1 and len(defer) < 6:
                print(f"[item {n}] standing bolt - leaving it until the lying bolts are sorted")
                defer.append((bolt["cx"], bolt["cy"]))
                n -= 1
                continue

            # Standing bolt: lay it down and inspect it properly on the next pass.
            # (Not if we just tried that, or there is no room - then it goes to hold.)
            if standing and not just_laid and lays < LAY_MAX_PER_RUN:
                fu, fv, free_mm = free_spot(frame)
                if free_mm >= LAY_MIN_FREE_MM:
                    print(f"[item {n}] STANDING - laying it down to inspect the shaft")
                    got, z_used = False, zp
                    for z_used in levels:
                        pos = await st.pick(bolt, [None], z_used)
                        got = pos is None or pos > GRIP_MISS_POS
                        if got:
                            break
                        await st.gripper.open()
                    if got:
                        ok = await st.lay_down(fu, fv, z_used)
                        print(f"[item {n}] " + ("laid down - re-inspecting" if ok
                                                else "lost it while laying down - re-scanning"))
                    else:
                        print(f"[item {n}] could not grip the standing bolt - re-scanning")
                        await st.go_home()
                    lays += 1
                    defer.clear()       # the sheet has changed; remembered positions are stale
                    just_laid = True
                    n -= 1          # same item: it gets its number and log row once inspected
                    continue
                print(f"[item {n}] standing, but only {free_mm:.0f} mm free on the sheet -> hold")

            decision = "hold" if standing else decide(score)
            t_dec = now()
            notes = []
            if just_laid:
                notes.append("was standing: laid down, then inspected" if not standing
                             else "still standing after a lay-down attempt")
            just_laid = False
            if standing:
                notes.append("standing upright" + (" (by depth height)" if standing_by_depth else "")
                             + ": shaft hidden from top camera")
            if rescan:
                notes.append("final scan: bolt left on sheet")
            row = {"item": n, "decision": decision,
                   "confidence": 1.0 if standing else round(decision_confidence(decision, score), 3),
                   "timestamp": iso(t_seen), "score": round(score, 4),
                   "height_mm": "" if height is None else round(height, 1), "pick_z": round(zp, 1),
                   "decided_at": iso(t_dec), "first_motion_at": "",
                   "latency_ms": "", "pick_tries": 0, "result": "", "note": ""}
            if st.last_pair:
                notes.append(f"v3 {st.last_pair[0]:.3f}, v4 {st.last_pair[1]:.3f}")
            print(f"[item {n}] score {score:.3f}"
                  + (f" (v3 {st.last_pair[0]:.2f}, v4 {st.last_pair[1]:.2f})" if st.last_pair else "")
                  + f" -> {decision.upper()} [{BIN_COLOUR[decision]}]"
                  f" (conf {row['confidence']})" + ("  [STANDING]" if standing else "")
                  + f"   height {row['height_mm']} mm"
                  + (f" (depth read {st.last_depth_ms} ms)" if height is not None else "")
                  + f" -> pick z {zp:.0f}"
                  + (f"   [{bolt['n_visible']} on sheet, clearance {bolt['clear_mm']:.0f} mm]"
                     if bolt.get("n_visible", 1) > 1 else ""))

            # look for the bins now, while the arm is still at home and out of the way
            bins_task = asyncio.create_task(st.locate_bins()) if find and decision != "hold" else None
            t_motion = [None]
            held = False
            for attempt in range(1, max(MAX_PICK_TRIES, len(levels)) + 1):
                row["pick_tries"] = attempt
                zp = levels[min(attempt - 1, len(levels) - 1)]
                row["pick_z"] = round(zp, 1)
                pos = await st.pick(bolt, t_motion, zp)
                held = pos is None or pos > GRIP_MISS_POS
                if held:
                    break
                if standing and attempt < len(levels):
                    print(f"[item {n}] standing bolt not caught at z {zp:.0f}; trying lower")
                    await st.gripper.open()
                    notes.append(f"standing: missed at z {zp:.0f}, went lower")
                    continue
                print(f"[item {n}] missed (gripper pos {pos}); re-locating")
                await st.gripper.open()
                await st.go_home()
                again = await st.wait_for_bolt(quiet=True, timeout=5.0)
                if again is None:
                    notes.append("bolt gone after miss")
                    break
                frame, bolt, _ = again
                notes.append("recovered: re-located after miss")

            row["first_motion_at"] = iso(t_motion[0])
            row["latency_ms"] = int((t_motion[0] - t_seen) * 1000)
            bins = (await bins_task) if bins_task else {}
            bin_xy = bins.get(decision)
            if held:
                ok, where = await st.place(decision, bin_xy,
                                           unreachable=decision in bins and bin_xy is None)
                if not ok:
                    row["result"] = "dropped in transit"
                    notes.append("lost grip on the way; final scan will re-check the sheet")
                elif where == "located":
                    row["result"] = (f"placed in {BIN_COLOUR[decision]} bin, located at"
                                     f" x {bin_xy[0]:.0f} y {bin_xy[1]:.0f}")
                elif where == "hold" and decision != "hold":
                    row["result"] = f"placed in {DROPS['hold']} ({BIN_COLOUR['hold']} bin)"
                    notes.append(f"{BIN_COLOUR[decision]} bin out of reach: held instead")
                else:
                    row["result"] = f"placed in {DROPS[decision]} ({BIN_COLOUR[decision]} bin)"
                    if find and decision != "hold":
                        notes.append("bin not seen by the overhead camera: saved pose used")
            else:
                await st.gripper.open()
                await st.go_home()
                row["result"] = "pick failed"
            row["note"] = "; ".join(notes)
            w.writerow(row)
            f.flush()
            print(f"[item {n}] {row['result']}   latency {row['latency_ms']} ms"
                  f"   (run time {now() - t_run:.0f} s)")
    finally:
        f.close()
        print(f"\nlog saved: {path}")


async def mode_score(st, aligned):
    out = ROOT / "logs"
    out.mkdir(exist_ok=True)
    while True:
        await asyncio.to_thread(input, "\nplace a bolt, press Enter to score (Ctrl+C to quit) ")
        frame, bolt, _ = await st.wait_for_bolt(quiet=True)
        s = await st.score(frame, bolt, aligned)
        x, y = pixel_to_world(bolt["cx"], bolt["cy"])
        stamp = f"{datetime.now():%H%M%S}"
        cv2.imwrite(str(out / f"score_{stamp}_{s:.3f}.jpg"), align_bolt(frame, bolt))
        hgt = await st.bolt_height(bolt)
        stand = ratio_of(bolt) < ROUND_RATIO or (is_standing(bolt)
                                                 and (hgt is None or hgt >= STANDING_TALL_MM))
        d = "HOLD [STANDING]" if stand else decide(s).upper()
        print(f"  height {hgt if hgt is None else round(hgt, 1)} mm -> pick z {pick_z(hgt):.0f}")
        if st.last_pair:
            print(f"  v3 {st.last_pair[0]:.3f}   v4 {st.last_pair[1]:.3f}   average {s:.3f}")
        print(f"score {s:.3f} -> {d}   ratio {bolt['length_px'] / max(bolt['width_px'], 1):.1f}   at x {x:.0f} y {y:.0f} mm,"
              f" angle {bolt['angle_deg']:.0f} deg, theta {gripper_theta(bolt['angle_deg']):.0f}")


async def mode_capture(st, label):
    out = ROOT / "data" / label
    out.mkdir(parents=True, exist_ok=True)
    n = len(list(out.glob("*.jpg")))
    print(f"saving aligned crops to {out}  ({n} already there)")
    print("place a bolt, take your hand away, press Enter. Type q + Enter to stop.")
    while True:
        if (await asyncio.to_thread(input, f"[{label} #{n + 1}] ")).strip().lower() == "q":
            break
        frame, bolt, _ = await st.wait_for_bolt(quiet=True)
        name = f"{label}_{datetime.now():%H%M%S_%f}.jpg"
        cv2.imwrite(str(out / name), align_bolt(frame, bolt))
        n += 1
        print(f"  saved {name}")
    print(f"{n} images in {out}")


async def mode_calibrate(st, spread_mm):
    """Robot-held teach points: exact pixel <-> arm pairs, no teleop tilt.

    The arm goes vertical (theta 0) to 5 spots, fingertips just above the
    sheet. You centre a SMALL bolt between the open fingers, press Enter; the
    arm lifts straight up, goes home, and the camera finds the bolt.
    """
    cx, cy = pixel_to_world(240, 240)            # centre of the crop, current map
    spots = [(0, 0), (spread_mm, spread_mm), (spread_mm, -spread_mm),
             (-spread_mm, spread_mm), (-spread_mm, -spread_mm)]
    z_place = Z_PICK + 8                          # fingertips ~12 mm above the sheet
    pairs = []
    await st.gripper.open()
    for i, (dx, dy) in enumerate(spots, 1):
        x, y = cx + dx, cy + dy
        await st.go_home()
        print(f"\n[point {i}/5] moving above x {x:.0f}, y {y:.0f} ... hand on the E-stop")
        await st.arm.move_to_position(down_pose(x, y, Z_HOVER, 0.0))
        await st.arm.move_to_position(down_pose(x, y, z_place, 0.0))
        await asyncio.to_thread(
            input, "  place a SMALL bolt centred between the open fingers, across them, "
                   "hand away, press Enter ")
        await st.arm.move_to_position(down_pose(x, y, Z_HOVER, 0.0))
        await st.go_home()
        frame, bolt, _ = await st.wait_for_bolt(quiet=True)
        pairs.append(((bolt["cx"], bolt["cy"]), (x, y)))
        print(f"  pixel ({bolt['cx']:.1f}, {bolt['cy']:.1f})  <->  arm ({x:.1f}, {y:.1f})")
        await asyncio.to_thread(input, "  remove the bolt, press Enter ")

    P = np.array([[u, v, 1.0] for (u, v), _ in pairs])
    W = np.array([w for _, w in pairs])
    A_new = np.linalg.lstsq(P, W, rcond=None)[0]
    res = np.linalg.norm(P @ A_new - W, axis=1)
    print("\nresiduals (mm):", " ".join(f"{r:.1f}" for r in res))
    print(f"scale mm/px: {np.linalg.norm(A_new[:2], axis=1).round(3)}")
    cal = ROOT / "calibration"
    (cal / "robot_teach_points.json").write_text(json.dumps(
        [{"px": list(p), "arm_xy": list(w)} for p, w in pairs], indent=1))
    if res.max() > 8:
        print("a residual is over 8 mm - a bolt was probably not centred; NOT saving the map")
        return
    (cal / "pixel_to_world.json").write_text(json.dumps(
        {"A": A_new.tolist(),
         "note": "[u,v,1] @ A -> [x_mm,y_mm]; robot-held teach points, theta 0, "
                 f"{datetime.now():%Y-%m-%d %H:%M}"}, indent=1))
    pick = dict(PICK)
    pick["xy_offset_mm"] = [0.0, 0.0]     # the map is now exact; no hand correction
    (cal / "pick_params.json").write_text(json.dumps(pick, indent=1))
    print("saved calibration/pixel_to_world.json; xy_offset reset to 0. Restart the script to use it.")


async def mode_check(st):
    """Hover just above the bolt, no grab - to eyeball the aim."""
    await st.gripper.open()
    while True:
        await st.go_home()
        await asyncio.to_thread(input, "\nplace a bolt, press Enter (Ctrl+C to quit) ")
        frame, bolt, _ = await st.wait_for_bolt(quiet=True)
        x, y = pixel_to_world(bolt["cx"], bolt["cy"])
        th = gripper_theta(bolt["angle_deg"])
        zp = pick_z(await st.bolt_height(bolt))
        print(f"  aiming at x {x:.0f} y {y:.0f}, theta {th:.0f}, would pick at z {zp:.0f}")
        await st.arm.move_to_position(down_pose(x, y, Z_HOVER, th))
        await st.arm.move_to_position(down_pose(x, y, zp + 15, th))
        await asyncio.to_thread(input, "  look: is the bolt centred between the fingers? Enter to go home ")
        await st.arm.move_to_position(down_pose(x, y, Z_HOVER, th))


async def mode_calibrate_overhead(st):
    """Fit overhead pixels -> arm mm from blue tape squares on the orange sheet.

    The wrist camera already knows where things on the sheet are in arm
    coordinates (that is how picking works). The overhead camera sees the same
    squares, so pairing the two views gives the overhead camera's map.
    """
    await st.gripper.open()
    await st.go_home()
    await asyncio.to_thread(input, "stick 5 blue tape squares (~2 cm) on the sheet: 4 near the sheet's "
                                   "corners, 1 in the middle. Hands away, then Enter ")
    await asyncio.sleep(0.5)
    # The WHOLE wrist image is used (the train-cam crop is smaller than the sheet);
    # the pick calibration extends to it by shifting pixels by the crop offset.
    full = await st.wrist_full_frame()
    wp, _ = find_sheet_markers(full, hint=(full.shape[1] // 2, full.shape[0] // 2),
                               s_min=110, v_min=0, min_area=150)
    world = [tuple(pixel_to_world(u - CROP_X0, v - CROP_Y0)) for u, v in wp]
    px, _ = find_sheet_markers(await st.overhead_frame())
    print(f"wrist camera sees {len(world)} markers, overhead camera sees {len(px)}")
    if len(world) != len(px) or len(px) < 4 or len(px) > 7:
        print("need the SAME number in both views, 4 to 7. Check nothing else is on the sheet, "
              "squares are not at the very edge, and try again.")
        return
    fit = match_and_fit(px, world)
    if fit is None:
        print("could not pair the two views - is the overhead camera still in its usual place?")
        return
    H, err = fit
    print("fit error per marker (mm): " + ", ".join(f"{e:.1f}" for e in err))
    if err.max() > 4.0:
        print("too large (> 4 mm) - not saved. Press the tape flat, spread the squares out, retry.")
        return
    OVERHEAD_CAL.write_text(json.dumps({"H": H.tolist(), "max_err_mm": float(err.max()),
                                        "n": len(px), "at": iso(now())}, indent=1))
    st.overhead_map = H
    print(f"saved {OVERHEAD_CAL.name}. Remove the tape, then:  python sort_loop.py bins")


async def mode_bins(st, go):
    """Print where the overhead camera puts each bin; --go hovers over them to check."""
    if st.overhead_map is None:
        sys.exit("no overhead calibration yet: python sort_loop.py calibrate-overhead")
    await st.go_home()
    bins = await st.locate_bins()
    for k in ("good", "reject"):
        print(f"  {k:6s} ({BIN_COLOUR[k]}): " + (f"x {bins[k][0]:.0f}  y {bins[k][1]:.0f} mm"
                                                  if bins.get(k) else
                                                  ("OUT OF REACH" if k in bins else "NOT FOUND")))
    if not go:
        return
    await st.gripper.grab()
    for k, xy in bins.items():
        if xy is None:
            continue
        x, y = xy
        await asyncio.to_thread(input, f"Enter = hover over the {BIN_COLOUR[k]} bin (hand on E-stop) ")
        await st.go_home()
        try:
            await st.arm.move_to_position(down_pose(x, y, Z_DROP, 0.0))
        except Exception as e:
            print(f"  planner refused: {str(e)[:120]}")
            continue
        await asyncio.to_thread(input, "  is the gripper over the middle of the bin? Enter = home ")
        await st.go_home()
    await st.gripper.open()


async def mode_laytest(st, theta):
    """Step through the lay-down move with EMPTY, closed fingers, pausing at each stage."""
    async def pause(msg):
        await asyncio.to_thread(input, f"  {msg}  [Enter = continue, Ctrl+C + E-stop = abort] ")
    await st.go_home()
    await st.gripper.grab()
    print(f"lay-down test at the sheet centre, as if holding a bolt gripped at z 200, theta {theta:.0f}")
    await pause("at home, fingers closed. Next: move to the tilted pose, high")
    await st.lay_down(240.0, 240.0, 200.0, pause=pause, theta=theta)
    print("done")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "score", "capture", "home", "calibrate", "check", "laytest",
                                     "calibrate-overhead", "bins"])
    ap.add_argument("--find-bins", action="store_true",
                    help="run: locate the good/reject bins with the overhead camera")
    ap.add_argument("--model", choices=["3", "4", "4loose", "both"], default="4loose",
                    help="which model version is loaded on the machine (sets the limits)")
    ap.add_argument("--go", action="store_true", help="bins: hover over each located bin")
    ap.add_argument("--theta", type=float, default=LAY_THETA, help="laytest: finger roll to try")
    ap.add_argument("--items", type=int, default=6)
    ap.add_argument("--raw", action="store_true",
                    help="send the raw crop instead of the aligned bolt (model v1 only)")
    ap.add_argument("--label", choices=["normal", "anomalous"])
    ap.add_argument("--spread", type=float, default=50.0,
                    help="calibrate: mm from the centre to each corner point")
    a = ap.parse_args()

    opts = RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"])
    robot = await RobotClient.at_address(ADDRESS, opts)
    try:
        st = Station(robot)
        if a.mode in ("run", "score"):
            use_limits_for(a.model)
            if a.model == "both":
                st.vision2 = VisionClient.from_robot(robot, VISION_V4)
        if a.mode == "run":
            await mode_run(st, a.items, not a.raw, a.find_bins)
        elif a.mode == "score":
            await mode_score(st, not a.raw)
        elif a.mode == "capture":
            if not a.label:
                sys.exit("capture needs --label normal or --label anomalous")
            await mode_capture(st, a.label)
        elif a.mode == "home":
            await st.go_home()
        elif a.mode == "calibrate":
            await mode_calibrate(st, a.spread)
        elif a.mode == "check":
            await mode_check(st)
        elif a.mode == "calibrate-overhead":
            await mode_calibrate_overhead(st)
        elif a.mode == "bins":
            await mode_bins(st, a.go)
        elif a.mode == "laytest":
            await mode_laytest(st, a.theta)
    finally:
        await robot.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstopped")

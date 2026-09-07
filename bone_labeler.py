# bone_labeler.py
# A computer vision tool that scans a person (webcam or photo) and overlays
# the SCIENTIFIC (anatomical) names of their bones, grouped into categories:
# BODY (torso), ARMS, LEGS, HANDS, and FACE.
#
# A normal camera cannot see through skin, so this does not literally detect
# bones the way an X-ray does. It detects visible body / face / hand
# landmarks (MediaPipe Holistic) and labels each one with the bone that
# anatomically corresponds to it. Treat it as an educational anatomy
# overlay, not a medical imaging tool.
#
# Install: pip install opencv-python mediapipe numpy
#
# Run on webcam (all categories on by default):
#     python bone_labeler.py
# While the window is open, toggle categories live with these keys, no
# restarting or command flags needed:
#     b = body (torso)   a = arms   l = legs   f = face   h = hands
#     q = quit
# The on-screen panel in the top-left shows which categories are currently on.
#
# You can still set the starting state from the command line if you want:
#     python bone_labeler.py --no-face --no-hands
# Label a single photo instead of the webcam (no live toggles here, flags only):
#     python bone_labeler.py --image photo.jpg --out labeled.jpg --no-hands
# Use a different camera:
#     python bone_labeler.py --webcam 1
#
# On first run this script auto-downloads the MediaPipe Holistic model
# (~a few MB) into ./models/. You need internet access for that one-time
# download.

import argparse
import math
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision import PoseLandmark as PL

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "holistic_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)

# ===========================================================================
# BONE MAPS
# ===========================================================================

# ---- TORSO: joints (single landmark -> bone name) --------------------------
TORSO_POINT_BONES = {
    PL.LEFT_SHOULDER: "Scapula",
    PL.RIGHT_SHOULDER: "Clavicle",
    PL.LEFT_HIP: "Pelvis (Ilium)",
    PL.RIGHT_HIP: "Pelvis (Ilium)",
}

# ---- TORSO: long bones (segment between two landmarks -> bone name) -------
TORSO_SEGMENT_BONES = [
    (PL.LEFT_SHOULDER, PL.RIGHT_SHOULDER, "Clavicle"),
    (PL.LEFT_HIP, PL.RIGHT_HIP, "Pelvic Girdle"),
    (PL.LEFT_SHOULDER, PL.LEFT_HIP, "Thoracic Spine (approx.)"),
    (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, "Thoracic Spine (approx.)"),
]

# ---- ARMS: joints -----------------------------------------------------------
ARM_POINT_BONES = {
    PL.LEFT_WRIST: "Carpals (L)",
    PL.RIGHT_WRIST: "Carpals (R)",
    PL.LEFT_ELBOW: "Humerus / Radius Joint (L)",
    PL.RIGHT_ELBOW: "Humerus / Radius Joint (R)",
}

# ---- ARMS: long bones -------------------------------------------------------
ARM_SEGMENT_BONES = [
    (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, "Humerus (L)"),
    (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, "Humerus (R)"),
    (PL.LEFT_ELBOW, PL.LEFT_WRIST, "Radius & Ulna (L)"),
    (PL.RIGHT_ELBOW, PL.RIGHT_WRIST, "Radius & Ulna (R)"),
]

# ---- LEGS: joints ------------------------------------------------------------
LEG_POINT_BONES = {
    PL.LEFT_KNEE: "Patella (L)",
    PL.RIGHT_KNEE: "Patella (R)",
    PL.LEFT_ANKLE: "Tarsals (L)",
    PL.RIGHT_ANKLE: "Tarsals (R)",
    PL.LEFT_HEEL: "Calcaneus (L)",
    PL.RIGHT_HEEL: "Calcaneus (R)",
    PL.LEFT_FOOT_INDEX: "Metatarsals & Phalanges (L)",
    PL.RIGHT_FOOT_INDEX: "Metatarsals & Phalanges (R)",
}

# ---- LEGS: long bones --------------------------------------------------------
LEG_SEGMENT_BONES = [
    (PL.LEFT_HIP, PL.LEFT_KNEE, "Femur (L)"),
    (PL.RIGHT_HIP, PL.RIGHT_KNEE, "Femur (R)"),
    (PL.LEFT_KNEE, PL.LEFT_ANKLE, "Tibia & Fibula (L)"),
    (PL.RIGHT_KNEE, PL.RIGHT_ANKLE, "Tibia & Fibula (R)"),
]

# ---- FACE: curated FaceMesh landmark indices -> skull/facial bone ---------
FACE_POINT_BONES = {
    9: "Frontal Bone",
    10: "Parietal Bone",
    168: "Nasal Bone",
    2: "Maxilla",
    152: "Mandible",
    234: "Zygomatic Bone (R)",
    454: "Zygomatic Bone (L)",
    127: "Temporal Bone (R)",
    356: "Temporal Bone (L)",
    33: "Orbital Rim (R)",
    263: "Orbital Rim (L)",
}

# ---- HANDS: MediaPipe hand landmark topology (21 points, fixed indices) --
# 0 WRIST, 1-4 THUMB, 5-8 INDEX, 9-12 MIDDLE, 13-16 RING, 17-20 PINKY
WRIST = 0
HAND_POINT_BONES = {WRIST: "Carpals"}

HAND_SEGMENT_BONES = [
    (1, 2, "1st Metacarpal (Thumb)"),
    (2, 3, "Proximal Phalanx (Thumb)"),
    (3, 4, "Distal Phalanx (Thumb)"),
    (WRIST, 5, "2nd Metacarpal (Index)"),
    (5, 6, "Proximal Phalanx (Index)"),
    (6, 7, "Middle Phalanx (Index)"),
    (7, 8, "Distal Phalanx (Index)"),
    (WRIST, 9, "3rd Metacarpal (Middle)"),
    (9, 10, "Proximal Phalanx (Middle)"),
    (10, 11, "Middle Phalanx (Middle)"),
    (11, 12, "Distal Phalanx (Middle)"),
    (WRIST, 13, "4th Metacarpal (Ring)"),
    (13, 14, "Proximal Phalanx (Ring)"),
    (14, 15, "Middle Phalanx (Ring)"),
    (15, 16, "Distal Phalanx (Ring)"),
    (WRIST, 17, "5th Metacarpal (Pinky)"),
    (17, 18, "Proximal Phalanx (Pinky)"),
    (18, 19, "Middle Phalanx (Pinky)"),
    (19, 20, "Distal Phalanx (Pinky)"),
]

# ===========================================================================
# STYLING
# ===========================================================================
FONT = cv2.FONT_HERSHEY_DUPLEX
BODY_FONT_SCALE = 0.55
FACE_FONT_SCALE = 0.5
HAND_FONT_SCALE = 0.45
HUD_FONT_SCALE = 0.5

TEXT_WHITE = (255, 255, 255)
TEXT_OUTLINE = (0, 0, 0)
POINT_COLOR = (60, 220, 255)
LINE_COLOR = (255, 255, 255)
LEADER_COLOR = (170, 170, 170)
HUD_ON_COLOR = (110, 220, 110)
HUD_OFF_COLOR = (110, 110, 220)
HUD_BG_COLOR = (30, 30, 30)

# Exponential-moving-average smoothing for landmark positions, to stop
# label text from shaking due to per-frame detection jitter. Lower = smoother
# but laggier, higher = snappier but jitterier. 1.0 disables smoothing.
SMOOTHING_ALPHA = 0.35

# key char, state dict key, on-screen label, in on-screen display order
TOGGLE_KEYS = [
    ("b", "body", "Body"),
    ("a", "arms", "Arms"),
    ("l", "legs", "Legs"),
    ("f", "face", "Face"),
    ("h", "hands", "Hands"),
]


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading holistic landmark model (first run only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


# Label placement: search outward from an anchor point for free space so
# labels don't overlap, drawing a thin leader line back to the anchor if
# the label had to move.
def _boxes_overlap(a, b, pad=3):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + pad < bx0 or ax0 - pad > bx1 or ay1 + pad < by0 or ay0 - pad > by1)


def _find_free_spot(anchor, text_size, placed_boxes, img_w, img_h,
                     max_radius=140, radius_step=14, angle_step_deg=30):
    tw, th = text_size
    ax, ay = anchor

    candidates = [(6, -6)]
    r = radius_step
    while r <= max_radius:
        for deg in range(0, 360, angle_step_deg):
            rad = math.radians(deg)
            candidates.append((int(r * math.cos(rad)), int(r * math.sin(rad))))
        r += radius_step

    for dx, dy in candidates:
        x, y = ax + dx, ay + dy
        box = (x, y - th - 4, x + tw + 4, y + 2)
        if box[0] < 0 or box[1] < 0 or box[2] > img_w or box[3] > img_h:
            continue
        if any(_boxes_overlap(box, pb) for pb in placed_boxes):
            continue
        return x, y, box

    x, y = ax + 6, ay - 6
    box = (x, y - th - 4, x + tw + 4, y + 2)
    return x, y, box


def draw_bold_text(img, text, x, y, font_scale, color=TEXT_WHITE):
    cv2.putText(img, text, (x, y), FONT, font_scale, TEXT_OUTLINE, 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, font_scale, color, 2, cv2.LINE_AA)


def place_label(img, text, anchor_x, anchor_y, font_scale, placed_boxes, img_w, img_h):
    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 2)
    x, y, box = _find_free_spot((anchor_x, anchor_y), (tw, th), placed_boxes, img_w, img_h)

    if abs(x - anchor_x) > 14 or abs(y - anchor_y) > 14:
        cv2.line(img, (anchor_x, anchor_y), (x, y), LEADER_COLOR, 1, cv2.LINE_AA)

    draw_bold_text(img, text, x, y, font_scale)
    placed_boxes.append(box)


# On-screen panel showing which categories are on/off and the key to toggle
# each one, drawn fresh every frame so it always reflects live key presses.
def draw_toggle_hud(frame, state):
    panel_w = 190
    panel_h = 24 + len(TOGGLE_KEYS) * 22 + 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 40), (8 + panel_w, 40 + panel_h), HUD_BG_COLOR, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = 40 + 20
    draw_bold_text(frame, "Toggle categories:", 16, y, HUD_FONT_SCALE)
    for key, state_key, label in TOGGLE_KEYS:
        y += 22
        is_on = state[state_key]
        status = "ON" if is_on else "OFF"
        color = HUD_ON_COLOR if is_on else HUD_OFF_COLOR
        line = f"[{key}] {label}: {status}"
        draw_bold_text(frame, line, 16, y, HUD_FONT_SCALE, color)


# ===========================================================================
# DRAWING PER CATEGORY
# ===========================================================================
def _pose_px(pose_landmarks, landmark_enum, w, h):
    x, y = pose_landmarks[landmark_enum.value]
    return int(x * w), int(y * h)


def _draw_pose_group(frame, pose_landmarks, w, h, placed_boxes, point_bones, segment_bones):
    if not pose_landmarks:
        return

    for a, b, name in segment_bones:
        try:
            xa, ya = _pose_px(pose_landmarks, a, w, h)
            xb, yb = _pose_px(pose_landmarks, b, w, h)
        except IndexError:
            continue
        cv2.line(frame, (xa, ya), (xb, yb), LINE_COLOR, 2, cv2.LINE_AA)
        mx, my = (xa + xb) // 2, (ya + yb) // 2
        place_label(frame, name, mx, my, BODY_FONT_SCALE, placed_boxes, w, h)

    for landmark_enum, bone_name in point_bones.items():
        try:
            x, y = _pose_px(pose_landmarks, landmark_enum, w, h)
        except IndexError:
            continue
        cv2.circle(frame, (x, y), 4, POINT_COLOR, -1)
        place_label(frame, bone_name, x, y, BODY_FONT_SCALE, placed_boxes, w, h)


def draw_torso(frame, pose_landmarks, w, h, placed_boxes):
    _draw_pose_group(frame, pose_landmarks, w, h, placed_boxes, TORSO_POINT_BONES, TORSO_SEGMENT_BONES)


def draw_arms(frame, pose_landmarks, w, h, placed_boxes):
    _draw_pose_group(frame, pose_landmarks, w, h, placed_boxes, ARM_POINT_BONES, ARM_SEGMENT_BONES)


def draw_legs(frame, pose_landmarks, w, h, placed_boxes):
    _draw_pose_group(frame, pose_landmarks, w, h, placed_boxes, LEG_POINT_BONES, LEG_SEGMENT_BONES)


def draw_face(frame, face_landmarks, w, h, placed_boxes):
    if not face_landmarks:
        return

    for idx, bone_name in FACE_POINT_BONES.items():
        try:
            px, py = face_landmarks[idx]
        except IndexError:
            continue
        x, y = int(px * w), int(py * h)
        cv2.circle(frame, (x, y), 3, POINT_COLOR, -1)
        place_label(frame, bone_name, x, y, FACE_FONT_SCALE, placed_boxes, w, h)


def draw_hand(frame, hand_landmarks, w, h, placed_boxes):
    if not hand_landmarks:
        return

    def px(i):
        x, y = hand_landmarks[i]
        return int(x * w), int(y * h)

    for a, b, name in HAND_SEGMENT_BONES:
        try:
            xa, ya = px(a)
            xb, yb = px(b)
        except IndexError:
            continue
        cv2.line(frame, (xa, ya), (xb, yb), LINE_COLOR, 2, cv2.LINE_AA)
        mx, my = (xa + xb) // 2, (ya + yb) // 2
        place_label(frame, name, mx, my, HAND_FONT_SCALE, placed_boxes, w, h)

    for idx, name in HAND_POINT_BONES.items():
        x, y = px(idx)
        cv2.circle(frame, (x, y), 3, POINT_COLOR, -1)
        place_label(frame, name, x, y, HAND_FONT_SCALE, placed_boxes, w, h)


# MediaPipe's Python API shape for landmark lists differs between versions:
# some return List[List[Landmark]] (one list per detection), others return a
# flat List[Landmark] directly. This normalizes either shape into a flat
# list for the first/primary detection, or None if nothing was detected.
def _flatten_landmarks(lm_container):
    if not lm_container:
        return None
    first = lm_container[0]
    if hasattr(first, "x"):
        return lm_container
    return first


def _landmarks_to_xy(landmarks):
    if not landmarks:
        return None
    return [(p.x, p.y) for p in landmarks]


# Pulls pose/face/left_hand/right_hand out of a detector result into plain
# (x, y) tuple lists, so drawing code and the smoother both work off simple
# data instead of MediaPipe's landmark objects.
def extract_landmarks(result):
    return {
        "pose": _landmarks_to_xy(_flatten_landmarks(result.pose_landmarks)),
        "face": _landmarks_to_xy(_flatten_landmarks(result.face_landmarks)),
        "left_hand": _landmarks_to_xy(_flatten_landmarks(result.left_hand_landmarks)),
        "right_hand": _landmarks_to_xy(_flatten_landmarks(result.right_hand_landmarks)),
    }


# Exponential moving average over (x, y) tuples to stop labels from shaking
# due to per-frame detection noise. Resets (no smoothing) whenever a part
# is not currently detected, or reappears with a different point count.
def smooth_landmarks(prev, current, alpha=SMOOTHING_ALPHA):
    if current is None:
        return None
    if prev is None or len(prev) != len(current):
        return current
    return [(alpha * cx + (1 - alpha) * px, alpha * cy + (1 - alpha) * py)
            for (cx, cy), (px, py) in zip(current, prev)]


def smooth_all(prev_landmarks, raw_landmarks):
    return {key: smooth_landmarks(prev_landmarks.get(key), raw_landmarks[key]) for key in raw_landmarks}


def annotate_frame(frame, landmarks, w, h, state):
    placed_boxes = []

    if state["body"] or state["arms"] or state["legs"]:
        pose = landmarks["pose"]
        if pose:
            if state["body"]:
                draw_torso(frame, pose, w, h, placed_boxes)
            if state["arms"]:
                draw_arms(frame, pose, w, h, placed_boxes)
            if state["legs"]:
                draw_legs(frame, pose, w, h, placed_boxes)

    if state["face"]:
        face = landmarks["face"]
        if face:
            draw_face(frame, face, w, h, placed_boxes)

    if state["hands"]:
        left_hand = landmarks["left_hand"]
        right_hand = landmarks["right_hand"]
        if left_hand:
            draw_hand(frame, left_hand, w, h, placed_boxes)
        if right_hand:
            draw_hand(frame, right_hand, w, h, placed_boxes)

    return frame


# ===========================================================================
# ENTRY POINTS
# ===========================================================================
def make_options(running_mode):
    # MediaPipe requires every confidence value to be in [0.0, 1.0] - there's
    # no "disable this part of the model" knob via confidence, so we always
    # run full detection here; the on-screen toggles only control what
    # annotate_frame() draws, not what the model detects internally.
    return HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=running_mode,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        min_face_detection_confidence=0.5,
    )


def run_webcam(camera_index, initial_state, width=1280, height=720):
    ensure_model()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    state = dict(initial_state)
    key_to_state = {key: state_key for key, state_key, _ in TOGGLE_KEYS}
    prev_landmarks = {"pose": None, "face": None, "left_hand": None, "right_hand": None}

    options = make_options(RunningMode.VIDEO)
    frame_index = 0
    with HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int(frame_index * (1000 / 30))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            frame_index += 1

            raw_landmarks = extract_landmarks(result)
            prev_landmarks = smooth_all(prev_landmarks, raw_landmarks)

            frame = annotate_frame(frame, prev_landmarks, w, h, state)
            draw_bold_text(frame, "Bone Labeler - press 'q' to quit", 10, 25, 0.6)
            draw_toggle_hud(frame, state)
            cv2.imshow("Bone Labeler", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            pressed = chr(key) if key < 128 else ""
            if pressed in key_to_state:
                state_key = key_to_state[pressed]
                state[state_key] = not state[state_key]

    cap.release()
    cv2.destroyAllWindows()


def run_image(image_path, out_path, state):
    ensure_model()
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = frame.shape[:2]
    options = make_options(RunningMode.IMAGE)

    with HolisticLandmarker.create_from_options(options) as landmarker:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks:
            print("No person / body detected in this image.")
            return
        landmarks = extract_landmarks(result)
        frame = annotate_frame(frame, landmarks, w, h, state)

    out_path = out_path or "bone_labeled_output.jpg"
    cv2.imwrite(out_path, frame)
    print(f"Saved labeled image to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Label bones on a detected human body / face / hands.",
    )
    parser.add_argument("--webcam", type=int, nargs="?", const=0,
                         help="Use webcam (optional device index, default 0)")
    parser.add_argument("--image", type=str, help="Path to an image file to label")
    parser.add_argument("--out", type=str, help="Output path for --image mode")

    parser.add_argument("--body", action=argparse.BooleanOptionalAction, default=True,
                         help="Starting state for torso bones: spine, clavicle, pelvis (default: on)")
    parser.add_argument("--arms", action=argparse.BooleanOptionalAction, default=True,
                         help="Starting state for arm bones: humerus, radius & ulna, carpals (default: on)")
    parser.add_argument("--legs", action=argparse.BooleanOptionalAction, default=True,
                         help="Starting state for leg bones: femur, tibia & fibula, patella, foot bones (default: on)")
    parser.add_argument("--face", action=argparse.BooleanOptionalAction, default=True,
                         help="Starting state for facial/skull bones (default: on)")
    parser.add_argument("--hands", action=argparse.BooleanOptionalAction, default=True,
                         help="Starting state for finger/hand bones (default: on)")

    args = parser.parse_args()
    initial_state = {
        "body": args.body,
        "arms": args.arms,
        "legs": args.legs,
        "face": args.face,
        "hands": args.hands,
    }

    if args.image:
        run_image(args.image, args.out, initial_state)
    else:
        run_webcam(args.webcam if args.webcam is not None else 0, initial_state)
import math
import os
import urllib.request
from collections import deque
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Auto-download the official MediaPipe Hand Landmarker model (~7.5 MB)
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")

# 2. Configure HandLandmarker for up to 2 hands (needed for "Freedom")
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & Palm
]

TIP_IDS = [4, 8, 12, 16, 20]

# History buffer of wrist X-positions to detect shaking/waving ("Bye")
wrist_x_history = deque(maxlen=15)


def get_finger_states(landmarks, handedness):
    """Returns [Thumb, Index, Middle, Ring, Pinky] as 1 (open) or 0 (closed)."""
    fingers = []

    # Thumb horizontal check adjusted for Left vs Right hand
    if handedness == "Right":
        fingers.append(1 if landmarks[TIP_IDS[0]].x < landmarks[TIP_IDS[0] - 1].x else 0)
    else:
        fingers.append(1 if landmarks[TIP_IDS[0]].x > landmarks[TIP_IDS[0] - 1].x else 0)

    # Index, Middle, Ring, Pinky vertical check
    for idx in range(1, 5):
        fingers.append(1 if landmarks[TIP_IDS[idx]].y < landmarks[TIP_IDS[idx] - 2].y else 0)

    return fingers


def is_letter_m(landmarks, fingers):
    """
    Detects the letter 'M' for 'Miller':
    1) ASL 'M': Index, Middle, Ring folded down over the Thumb (Pinky closed),
       with the thumb tip tucked near the ring/pinky base.
    2) Three-finger 'M': Index, Middle, and Ring up (Thumb & Pinky tucked).
    """
    # Three-finger 'M' shape: [Thumb=0, Index=1, Middle=1, Ring=1, Pinky=0]
    if fingers == [0, 1, 1, 1, 0]:
        return True

    # ASL 'M' shape: all 4 fingers folded down, thumb tucked across palm under ring finger
    if fingers[1:] == [0, 0, 0, 0]:
        thumb_tip = landmarks[4]
        ring_mcp = landmarks[13]
        pinky_mcp = landmarks[17]
        dist_to_ring_base = math.hypot(thumb_tip.x - ring_mcp.x, thumb_tip.y - ring_mcp.y)
        dist_to_pinky_base = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
        if dist_to_ring_base < 0.08 or dist_to_pinky_base < 0.08:
            return True

    return False


def is_shaking_hand(wrist_x, fingers):
    """Detects side-to-side waving/shaking motion ('Bye') when hand is open."""
    wrist_x_history.append(wrist_x)
    if len(wrist_x_history) < 10 or sum(fingers) < 3:
        return False

    # Count left-right direction reversals with meaningful movement
    reversals = 0
    last_dir = 0
    for i in range(1, len(wrist_x_history)):
        dx = wrist_x_history[i] - wrist_x_history[i - 1]
        if abs(dx) > 0.015:
            direction = 1 if dx > 0 else -1
            if last_dir != 0 and direction != last_dir:
                reversals += 1
            last_dir = direction

    return reversals >= 2


def are_hands_joined(hand1_landmarks, hand2_landmarks):
    """Detects two hands joined together (Namaste / clasp) for 'Freedom'."""
    # Compare average distance between wrists (0), middle knuckles (9), and fingertips (12)
    key_points = [0, 9, 12]
    total_dist = 0.0
    for idx in key_points:
        p1 = hand1_landmarks[idx]
        p2 = hand2_landmarks[idx]
        total_dist += math.hypot(p1.x - p2.x, p1.y - p2.y)

    avg_dist = total_dist / len(key_points)
    return avg_dist < 0.12


def draw_hand_skeleton(frame, landmarks):
    """Draws 21 hand landmarks and connections."""
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for cx, cy in points:
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)


# 3. Start Webcam Capture
cap = cv2.VideoCapture(0)
frame_timestamp_ms = 0

print("Gestures: 0-5 | 'M' = Miller | Shake Hand = Bye | Join Both Hands = Freedom")
print("Press 'q' to quit.")

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms += 33

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        label_text = "No Hand Detected"

        if result.hand_landmarks:
            # Draw skeletons for all detected hands
            for hand_lms in result.hand_landmarks:
                draw_hand_skeleton(frame, hand_lms)

            # Priority 1: Two hands joined together -> "Freedom"
            if len(result.hand_landmarks) == 2 and are_hands_joined(
                result.hand_landmarks[0], result.hand_landmarks[1]
            ):
                label_text = "Freedom"
                wrist_x_history.clear()
            else:
                # Single-hand analysis
                hand_lms = result.hand_landmarks[0]
                handedness = result.handedness[0][0].category_name
                fingers = get_finger_states(hand_lms, handedness)

                # Priority 2: Shaking / Waving hand -> "Bye"
                if is_shaking_hand(hand_lms[0].x, fingers):
                    label_text = "Bye"
                # Priority 3: "M" gesture -> "Miller"
                elif is_letter_m(hand_lms, fingers):
                    label_text = "Miller"
                # Priority 4: Numbers 0 to 5
                else:
                    count = sum(fingers)
                    label_text = f"Number: {count}"
        else:
            wrist_x_history.clear()

        # Display result banner
        cv2.rectangle(frame, (10, 10), (420, 65), (0, 0, 0), -1)
        cv2.putText(
            frame,
            label_text,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Custom Hand Gesture Recognition", frame)

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
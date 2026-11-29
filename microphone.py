import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request
import pyautogui

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import HandLandmarksConnections, FaceLandmarksConnections

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
HandLandmarkerResult = vision.HandLandmarkerResult
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
FaceLandmarkerResult = vision.FaceLandmarkerResult
RunningMode = vision.RunningMode

MOUTH_LANDMARKS = list(range(13, 96))

THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
WRIST = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

gesture_start_time = None
gesture_detected = False
cooldown = 0
microphone_active = False
hand_was_near_mouth = False  # Track if hand was previously near mouth
clicked = False  # Track if we already clicked

latest_hand_result = None
latest_face_result = None

def hand_result_callback(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_hand_result
    latest_hand_result = result

def face_result_callback(result: FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_face_result
    latest_face_result = result

hand_model_path = 'hand_landmarker.task'
face_model_path = 'face_landmarker.task'

if not os.path.exists(hand_model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        hand_model_path
    )

if not os.path.exists(face_model_path):
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        face_model_path
    )

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_model_path),
    running_mode=RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=hand_result_callback
)

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=face_model_path),
    running_mode=RunningMode.LIVE_STREAM,
    num_faces=1,
    min_face_detection_confidence=0.7,
    min_face_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=face_result_callback
)

hand_landmarker = HandLandmarker.create_from_options(hand_options)
face_landmarker = FaceLandmarker.create_from_options(face_options)

def get_mouth_center(face_landmarks, w, h):
    mouth_points = []
    for idx in MOUTH_LANDMARKS:
        if idx < len(face_landmarks):
            lm = face_landmarks[idx]
            mouth_points.append((int(lm.x * w), int(lm.y * h)))
    if mouth_points:
        xs, ys = zip(*mouth_points)
        return (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
    return None

def get_hand_fingertips(hand_landmarks, w, h):
    fingertips = {}
    for name, idx in [("thumb", THUMB_TIP), ("index", INDEX_TIP), ("middle", MIDDLE_TIP), ("ring", RING_TIP), ("pinky", PINKY_TIP)]:
        if idx < len(hand_landmarks):
            lm = hand_landmarks[idx]
            fingertips[name] = (int(lm.x * w), int(lm.y * h))
    return fingertips

def is_hand_near_mouth(fingertips, mouth_center, threshold=80):
    if mouth_center is None:
        return False
    for tip in fingertips.values():
        dist = np.sqrt((tip[0] - mouth_center[0])**2 + (tip[1] - mouth_center[1])**2)
        if dist < threshold:
            return True
    return False

def is_hand_microphone_gesture(hand_landmarks, w, h):
    if len(hand_landmarks) < 21:
        return False

    lm = hand_landmarks
    thumb_tip = np.array([lm[THUMB_TIP].x * w, lm[THUMB_TIP].y * h])
    index_tip = np.array([lm[INDEX_TIP].x * w, lm[INDEX_TIP].y * h])
    middle_tip = np.array([lm[MIDDLE_TIP].x * w, lm[MIDDLE_TIP].y * h])
    ring_tip = np.array([lm[RING_TIP].x * w, lm[RING_TIP].y * h])
    pinky_tip = np.array([lm[PINKY_TIP].x * w, lm[PINKY_TIP].y * h])
    wrist = np.array([lm[WRIST].x * w, lm[WRIST].y * h])

    fingers_folded = all(
        np.linalg.norm(fingertip - wrist) < np.linalg.norm(thumb_tip - wrist) * 1.2
        for fingertip in [index_tip, middle_tip, ring_tip, pinky_tip]
    )

    thumb_extended = lm[THUMB_TIP].y < lm[3].y

    return fingers_folded and thumb_extended

print("Starting hand-to-mouth microphone detector...")
print("Make a fist with thumb extended (like holding a mic) near your mouth to toggle microphone")
print("Press 'q' to quit")

pyautogui.FAILSAFE = True  # Move mouse to corner to stop
mic_icon_path = os.path.join(os.path.dirname(__file__), 'assets', 'mic.png')

frame_timestamp = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    hand_landmarker.detect_async(mp_image, frame_timestamp)
    face_landmarker.detect_async(mp_image, frame_timestamp)
    frame_timestamp += 1

    mouth_center = None
    if latest_face_result and latest_face_result.face_landmarks:
        for face_landmarks in latest_face_result.face_landmarks:
            mouth_center = get_mouth_center(face_landmarks, w, h)
            if mouth_center:
                cv2.circle(frame, mouth_center, 5, (0, 255, 255), -1)

            drawing_utils.draw_landmarks(
                frame,
                face_landmarks,
                FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                drawing_utils.DrawingSpec(color=(80, 255, 10), thickness=1, circle_radius=1),
                drawing_utils.DrawingSpec(color=(80, 255, 121), thickness=1, circle_radius=1)
            )

    mic_gesture_detected = False
    hand_near_mouth = False

    if latest_hand_result and latest_hand_result.hand_landmarks:
        for hand_landmarks in latest_hand_result.hand_landmarks:
            fingertips = get_hand_fingertips(hand_landmarks, w, h)
            for tip in fingertips.values():
                cv2.circle(frame, tip, 8, (0, 255, 0), -1)

            mic_gesture = is_hand_microphone_gesture(hand_landmarks, w, h)
            near_mouth = is_hand_near_mouth(fingertips, mouth_center)

            if mic_gesture and near_mouth:
                mic_gesture_detected = True
                hand_near_mouth = True

                for tip in fingertips.values():
                    cv2.circle(frame, tip, 15, (0, 0, 255), 3)

            drawing_utils.draw_landmarks(
                frame,
                hand_landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                drawing_utils.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                drawing_utils.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
            )

    # Track state transition for hand near mouth
    if mic_gesture_detected and not hand_was_near_mouth:
        # Hand just arrived at mouth - reset clicked for new gesture
        hand_was_near_mouth = True
        clicked = False

    if mic_gesture_detected:
        if gesture_start_time is None:
            gesture_start_time = time.time()
        elif time.time() - gesture_start_time > 1.0 and cooldown == 0:
            microphone_active = not microphone_active
            gesture_detected = True
            gesture_start_time = None
            cooldown = 30

            # Click the microphone icon using pyautogui
            if not clicked:
                try:
                    print(f"Looking for icon at: {mic_icon_path}")
                    print(f"File exists: {os.path.exists(mic_icon_path)}")
                    # Use high confidence to avoid false matches
                    mic_location = pyautogui.locateOnScreen(mic_icon_path, confidence=0.85)
                    if mic_location:
                        center = pyautogui.center(mic_location)
                        pyautogui.click(center.x, center.y)
                        print(f"Clicked microphone icon at {center}")
                        clicked = True
                    else:
                        print("Microphone icon not found on screen (confidence 0.85)")
                except Exception as e:
                    print(f"Error clicking microphone icon: {type(e).__name__}: {e}")
    else:
        gesture_start_time = None
        # Hand removed from mouth
        hand_was_near_mouth = False

    if cooldown > 0:
        cooldown -= 1

    status_color = (0, 255, 0) if microphone_active else (0, 0, 255)
    status_text = "MICROPHONE: ON" if microphone_active else "MICROPHONE: OFF"

    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    if gesture_detected:
        cv2.putText(frame, "GESTURE DETECTED!", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        gesture_detected = False

    if gesture_start_time:
        progress = min((time.time() - gesture_start_time) / 1.0, 1.0)
        cv2.rectangle(frame, (20, 130), (20 + int(200 * progress), 150), (255, 255, 0), -1)
        cv2.rectangle(frame, (20, 130), (220, 150), (255, 255, 255), 2)

    cv2.imshow("Hand-to-Mouth Microphone Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hand_landmarker.close()
face_landmarker.close()
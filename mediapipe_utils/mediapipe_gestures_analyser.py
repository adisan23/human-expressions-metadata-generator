from enum import Enum
from mediapipe_utils import mediapipe_detector

#Constants
SCRATCHING_DIST_THRESHOLD = 0.25
MOUTH_OPEN_DIST_THRESHOLD = 0.03
HAND_RAISE_Y_DIFF_THRESHOLD = 0.07
MIN_LANDMARK_VISIBILITY = 0.5
DEBUG_LOGGING = True  # Toggle for printing logs

#Gesture Labels
class Gestures(Enum):
    SCRATCHING_HEAD = "Scratching head"
    MOUTH_OPEN = "Mouth open"
    BOTH_HANDS_RAISED = "Both hands raised"
    ONE_HAND_RAISED = "One hand raised"

#Gesture Detection Functions

def is_scratching_head(wrist, nose):
    if not wrist or not nose:
        if DEBUG_LOGGING:
            print("SCRATCHING HEAD: Missing wrist or nose data.")
        return False

    dx = abs(wrist["x"] - nose["x"])
    dy = abs(wrist["y"] - nose["y"])
    distance = (dx**2 + dy**2) ** 0.5
    if DEBUG_LOGGING:
        print(f"SCRATCHING HEAD: WRIST-NOSE distance = {distance:.4f}")
    return distance < SCRATCHING_DIST_THRESHOLD

def is_mouth_open(face_landmarks):
    if not face_landmarks:
        if DEBUG_LOGGING:
            print("MOUTH OPEN: No face landmarks provided.")
        return False

    upper = face_landmarks.get("UPPER_LIP")
    lower = face_landmarks.get("LOWER_LIP")

    if not upper or not lower:
        if DEBUG_LOGGING:
            print("MOUTH OPEN: Missing upper or lower lip landmarks.")
        return False

    lip_distance = abs(upper["y"] - lower["y"])
    if DEBUG_LOGGING:
        print(f"MOUTH OPEN: Lip vertical distance = {lip_distance:.4f}")
    return lip_distance > MOUTH_OPEN_DIST_THRESHOLD

def detect_hand_raise(wrist, shoulder):
    if not wrist or not shoulder:
        if DEBUG_LOGGING:
            print("HAND RAISE: Missing wrist or shoulder.")
        return False

    if wrist.get("visibility", 1.0) < MIN_LANDMARK_VISIBILITY or shoulder.get("visibility", 1.0) < MIN_LANDMARK_VISIBILITY:
        if DEBUG_LOGGING:
            print("HAND RAISE: Low landmark visibility.")
        return False

    vertical_diff = shoulder["y"] - wrist["y"]
    if DEBUG_LOGGING:
        print(f"HAND RAISE: Shoulder-wrist Y diff = {vertical_diff:.4f}")
    return vertical_diff > HAND_RAISE_Y_DIFF_THRESHOLD

#Main Gesture Detector

def mediapipe_gestures_analyser_detect_gestures(pose_landmarks, face_landmarks=None):
    gestures = {}

    right_wrist = left_wrist = nose = right_shoulder = left_shoulder = None

    if pose_landmarks:
        right_wrist = pose_landmarks.get("RIGHT_WRIST")
        left_wrist = pose_landmarks.get("LEFT_WRIST")
        nose = pose_landmarks.get("NOSE")
        right_shoulder = pose_landmarks.get("RIGHT_SHOULDER")
        left_shoulder = pose_landmarks.get("LEFT_SHOULDER")

    # Scratching Head
    if is_scratching_head(right_wrist, nose) or is_scratching_head(left_wrist, nose):
        gestures[Gestures.SCRATCHING_HEAD] = True
        if DEBUG_LOGGING:
            print("Detected: SCRATCHING_HEAD")

    # Hands Raised
    left_raised = detect_hand_raise(left_wrist, left_shoulder)
    right_raised = detect_hand_raise(right_wrist, right_shoulder)

    if left_raised and right_raised:
        gestures[Gestures.BOTH_HANDS_RAISED] = True
        if DEBUG_LOGGING:
            print("Detected: BOTH_HANDS_RAISED")
    elif left_raised or right_raised:
        gestures[Gestures.ONE_HAND_RAISED] = True
        if DEBUG_LOGGING:
            print("Detected: ONE_HAND_RAISED")

    # Mouth Open
    if is_mouth_open(face_landmarks):
        gestures[Gestures.MOUTH_OPEN] = True
        if DEBUG_LOGGING:
            print("Detected: MOUTH_OPEN")

    return gestures

#Formatter & Wrapper

def mediapipe_gestures_analyser_format_gestures_to_text(gestures):
    return ", ".join([gesture.value for gesture, detected in gestures.items() if detected])

def mediapipe_gestures_analyser_get_gestures(pose_results, face_results, mp_pose):
    pose_landmarks = mediapipe_detector.mediapipe_detector_extract_pose_landmarks(pose_results, mp_pose)
    face_landmarks = mediapipe_detector.mediapipe_detector_extract_face_landmarks(face_results)
    return mediapipe_gestures_analyser_detect_gestures(pose_landmarks, face_landmarks)

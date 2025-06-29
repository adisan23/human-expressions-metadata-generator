import cv2
import mediapipe as mp
import os
import json

#Constants for Detection Configuration
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5
POSE_VISIBILITY_THRESHOLD = 0.5

HANDS_MIN_DETECTION_CONFIDENCE = 0.5
HANDS_MIN_TRACKING_CONFIDENCE = 0.5

FACE_MIN_DETECTION_CONFIDENCE = 0.5
FACE_MIN_TRACKING_CONFIDENCE = 0.5

#Landmark Indices for Hand and Face
HAND_LANDMARKS = {
    "WRIST": 0,
    "THUMB_TIP": 4,
    "INDEX_TIP": 8,
    "MIDDLE_TIP": 12,
    "RING_TIP": 16,
    "PINKY_TIP": 20,
    "INDEX_PIP": 6,
    "MIDDLE_PIP": 10,
}

FACE_LANDMARKS = {
    "NOSE_TIP": 1,
    "UPPER_LIP": 13,
    "LOWER_LIP": 14,
    "LEFT_EYE_OUTER": 33,
    "RIGHT_EYE_OUTER": 263
}


def mediapipe_detector_init_detectors():
    """
    Initialize all MediaPipe detectors with tuned confidence values.
    """
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_mesh

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE
    )

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=HANDS_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=HANDS_MIN_TRACKING_CONFIDENCE
    )

    face = mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=FACE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=FACE_MIN_TRACKING_CONFIDENCE
    )

    return {
        "pose": pose,
        "hands": hands,
        "face": face,
        "mp_pose": mp_pose
    }


def mediapipe_detector_extract_pose_landmarks(results, mp_pose, visibility_threshold=POSE_VISIBILITY_THRESHOLD):
    """
    Extract pose landmarks as a named dictionary, filtered by visibility.
    """
    landmarks = {}
    if results.pose_landmarks:
        for lm_name in mp_pose.PoseLandmark:
            lm = results.pose_landmarks.landmark[lm_name.value]
            if lm.visibility >= visibility_threshold:
                landmarks[lm_name.name] = {
                    "x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility
                }
    return landmarks


def mediapipe_detector_extract_hands_landmarks(results):
    """
    Extract hand landmarks for each detected hand.
    """
    hand_landmarks = []
    if results.multi_hand_landmarks:
        for hand_landmark in results.multi_hand_landmarks:
            hand_points = {
                f"LANDMARK_{idx}": {"x": lm.x, "y": lm.y, "z": lm.z}
                for idx, lm in enumerate(hand_landmark.landmark)
            }
            hand_landmarks.append(hand_points)
    return hand_landmarks


def mediapipe_detector_extract_face_landmarks(results):
    """
    Extract face landmarks from the first detected face.
    """
    face_landmarks = {}
    if results.multi_face_landmarks:
        for idx, lm in enumerate(results.multi_face_landmarks[0].landmark):
            face_landmarks[f"LANDMARK_{idx}"] = {
                "x": lm.x, "y": lm.y, "z": lm.z
            }
    return face_landmarks

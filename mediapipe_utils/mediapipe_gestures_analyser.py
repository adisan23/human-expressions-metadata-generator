from enum import Enum


from mediapipe_utils import mediapipe_detector

class Gestures(Enum):
    '''
    Gestures based on parts of the body
    '''
    SCRATCHING_HEAD = "Scratching head"


def is_scratching_head(wrist, nose):
    if not wrist or not nose:
        return False
    dx = abs(wrist["x"] - nose["x"])
    dy = abs(wrist["y"] - nose["y"])
    distance = (dx**2 + dy**2)**0.5  
    print(f"WRIST-NOSE distance: {distance}")
    return distance < 0.3  

def mediapipe_gestures_analyser_detect_gestures(pose_landmarks):
    """
    Returns a dict of detected gestures.
    For now: detects scratching head (right hand near forehead/nose).
    """
    gestures = {}

    if pose_landmarks:
        right_wrist = pose_landmarks.get("RIGHT_WRIST")
        left_wrist = pose_landmarks.get("LEFT_WRIST")
        nose = pose_landmarks.get("NOSE")

    if is_scratching_head(right_wrist, nose) or is_scratching_head(left_wrist, nose):
        gestures[Gestures.SCRATCHING_HEAD] = True
 

    return gestures


def mediapipe_gestures_analyser_format_gestures_to_text(gestures):
    """
    Converts gestures dict to human-readable pose description.
    """
    pose_desc_list = []

    if gestures.get(Gestures.SCRATCHING_HEAD):
        pose_desc_list.append(Gestures.SCRATCHING_HEAD.value)

    return ", ".join(pose_desc_list)


def mediapipe_gestures_analyser_get_gestures(pose_results, mp_pose):
    pose_landmarks = mediapipe_detector.mediapipe_detector_extract_pose_landmarks(pose_results, mp_pose)
    gestures = mediapipe_gestures_analyser_detect_gestures(pose_landmarks)

    return gestures
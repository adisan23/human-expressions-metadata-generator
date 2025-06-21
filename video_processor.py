import cv2
import mediapipe as mp
import os
import json

#landmark indices
HAND_LANDMARKS = {
    "WRIST": 0,
    "THUMB_TIP": 4,
    "INDEX_TIP": 8,
    "MIDDLE_TIP": 12,
    "RING_TIP": 16,
    "PINKY_TIP": 20,
    "INDEX_PIP": 6,   # middle joint
    "MIDDLE_PIP": 10,
}

#Face landmark indices
FACE_LANDMARKS = {
    "NOSE_TIP": 1,
    "UPPER_LIP": 13,
    "LOWER_LIP": 14,
    "LEFT_EYE_OUTER": 33,
    "RIGHT_EYE_OUTER": 263
}

def init_detectors():
    """
    Initialize all MediaPipe detectors and return them as a dictionary
    """
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_mesh

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    face = mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return {
        "pose": pose,
        "hands": hands,
        "face": face,
        "mp_pose": mp_pose
    }

def extract_pose_landmarks(results, mp_pose):
    """
    Extract pose landmarks as a named dictionary.
    """
    landmarks = {}
    if results.pose_landmarks:
        for lm_name in mp_pose.PoseLandmark:
            lm = results.pose_landmarks.landmark[lm_name.value]
            landmarks[lm_name.name] = {
                "x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility
            }
    return landmarks

def extract_hands_landmarks(results):
    """
    Extract hand landmarks as a list of dictionaries (one per hand).
    """
    hand_landmarks = []
    if results.multi_hand_landmarks:
        for hand_landmark in results.multi_hand_landmarks:
            hand_points = {}
            for idx, lm in enumerate(hand_landmark.landmark):
                hand_points[f"LANDMARK_{idx}"] = {
                    "x": lm.x, "y": lm.y, "z": lm.z
                }
            hand_landmarks.append(hand_points)
    return hand_landmarks

def extract_face_landmarks(results):
    """
    Extract face landmarks as a dictionary (only first face assumed).
    """
    face_landmarks = {}
    if results.multi_face_landmarks:
        for idx, lm in enumerate(results.multi_face_landmarks[0].landmark):
            face_landmarks[f"LANDMARK_{idx}"] = {
                "x": lm.x, "y": lm.y, "z": lm.z
            }
    return face_landmarks

def get_pose_description(pose_results, mp_pose):
    """
    Use pose landmarks to detect simple hand raise.
    """
    if not pose_results.pose_landmarks:
        return "No Pose Detected"

    lw = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST]
    ls = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
    rw = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]
    rs = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]

    margin = 0.05
    left_visible = lw.visibility > 0.5
    right_visible = rw.visibility > 0.5

    left_hand_raised = left_visible and (lw.y + margin < ls.y)
    right_hand_raised = right_visible and (rw.y + margin < rs.y)

    if left_hand_raised and right_hand_raised:
        return "Both Hands Raised"
    elif left_hand_raised:
        return "Left Hand Raised"
    elif right_hand_raised:
        return "Right Hand Raised"
    else:
        return "Hands Down"
    
def get_hand_description(hands_landmarks):
    """
    Use hand landmarks to detect pointing or peace sign.
    For now: detect if index finger is extended.
    """
    if not hands_landmarks:
        return "No Hands Detected"

    descs = []

    for hand in hands_landmarks:
        index_tip = hand[f"LANDMARK_{HAND_LANDMARKS['INDEX_TIP']}"]
        index_pip = hand[f"LANDMARK_{HAND_LANDMARKS['INDEX_PIP']}"]

        # Tip higher than pip means finger extended upwards
        if index_tip["y"] < index_pip["y"]:
            descs.append("Index Finger Extended")
        else:
            descs.append("Index Finger Bent")

    return ", ".join(descs)

def get_face_description(face_landmarks):
    """
    Use face landmarks to detect mouth open.
    """
    if not face_landmarks:
        return "No Face Detected"

    upper = face_landmarks[f"LANDMARK_{FACE_LANDMARKS['UPPER_LIP']}"]
    lower = face_landmarks[f"LANDMARK_{FACE_LANDMARKS['LOWER_LIP']}"]

    lip_distance = abs(upper["y"] - lower["y"])

    if lip_distance > 0.03:
        return "Mouth Open"
    else:
        return "Mouth Closed"

def append_metadata_debug(metadata, frame_num, timestamp, pose_landmarks, hands_landmarks, face_landmarks, description):
    """
    Add one frame's metadata to the list.
    """
    metadata.append({
        "frame": frame_num,
        "timestamp": round(timestamp, 2),
        "pose_landmarks": pose_landmarks,
        "hand_landmarks": hands_landmarks,
        "face_landmarks": face_landmarks,
        "description": description
    })

def append_metadata(metadata, frame_num, timestamp,description):
    """
    Add one frame's metadata to the list.
    """
    metadata.append({
        "frame": frame_num,
        "timestamp": round(timestamp, 2),
        "description": description
    })

def create_output_file(video_path, metadata, debug_enabled):
    """
    Save the metadata JSON to output folder.
    """
    os.makedirs("output", exist_ok=True)
    base = os.path.splitext(os.path.basename(video_path))[0]

    if debug_enabled:
        out_file = os.path.join("output", f"{base}_debug_metadata.json")
    else:
        out_file = os.path.join("output", f"{base}_metadata.json")

    with open(out_file, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved pose, hands, face metadata to {out_file}")

def process_video(video_path, debug_enabled):
    """
    Main processing pipeline:
    - Open video
    - Run pose, hands, face detection per frame
    - Extract and label landmarks
    - Generate simple description
    - Save JSON
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"FPS: {fps} | Total Frames: {frame_count}")

        detectors = init_detectors()
        pose = detectors["pose"]
        hands = detectors["hands"]
        face = detectors["face"]
        mp_pose = detectors["mp_pose"]

        metadata = []
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(rgb)
            hands_results = hands.process(rgb)
            face_results = face.process(rgb)

            # Extract landmarks
            pose_landmarks = extract_pose_landmarks(pose_results, mp_pose)
            hands_landmarks = extract_hands_landmarks(hands_results)
            face_landmarks = extract_face_landmarks(face_results)

            pose_desc = get_pose_description(pose_results, mp_pose)
            hand_desc = get_hand_description(hands_landmarks)
            face_desc = get_face_description(face_landmarks)    

            description = f"{pose_desc}; {hand_desc}; {face_desc}"

            timestamp = frame_num / fps

            if(debug_enabled):
                # Optional: limit for testing
                #
                #if frame_num >= 200:
                #    break
                append_metadata_debug(metadata, frame_num, timestamp, pose_landmarks, hands_landmarks, face_landmarks, description)
            else:
                append_metadata(metadata, frame_num, timestamp, description)

            frame_num += 1

          

        cap.release()
        pose.close()
        hands.close()
        face.close()

        create_output_file(video_path, metadata, debug_enabled)
        return True

    except Exception as e:
        print(f"Error: {e}")
        return False

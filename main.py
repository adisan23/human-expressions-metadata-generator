from video_processor import (
    init_detectors,
    extract_pose_landmarks,
    extract_hands_landmarks,
    extract_face_landmarks,
    get_pose_description,
    get_hand_description,
    get_face_description,
    append_metadata_debug,
    append_metadata,
    create_output_file
)

from clip_detector import CLIPDetector
import cv2

def process_video_combined(video_path, debug_enabled):
    """
    Combines MediaPipe + CLIP in one pipeline.
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"FPS: {fps} | Total Frames: {frame_count}")

        # Init detectors
        detectors = init_detectors()
        pose = detectors["pose"]
        hands = detectors["hands"]
        face = detectors["face"]
        mp_pose = detectors["mp_pose"]

        # Init CLIP
        clip_detector = CLIPDetector()

        metadata = []
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            #MediaPipe
            pose_results = pose.process(rgb)
            hands_results = hands.process(rgb)
            face_results = face.process(rgb)

            pose_landmarks = extract_pose_landmarks(pose_results, mp_pose)
            hands_landmarks = extract_hands_landmarks(hands_results)
            face_landmarks = extract_face_landmarks(face_results)

            pose_desc = get_pose_description(pose_results, mp_pose)
            hand_desc = get_hand_description(hands_landmarks)
            face_desc = get_face_description(face_landmarks)

            #CLIP
            clip_desc = clip_detector.get_description(frame)

            #Combine 
            description = f"Pose: {pose_desc}; Hands: {hand_desc}; Face: {face_desc}; CLIP: {clip_desc}"
            timestamp = frame_num / fps

            if debug_enabled:
                append_metadata_debug(metadata, frame_num, timestamp, pose_landmarks, hands_landmarks, face_landmarks, description)
            else:
                append_metadata(metadata, frame_num, timestamp, description)

            frame_num += 1

            # Optional test limit:
            # if frame_num >= 200:
            #     break

        cap.release()
        pose.close()
        hands.close()
        face.close()

        create_output_file(video_path, metadata, debug_enabled)
        return True

    except Exception as e:
        print(f"Error: {e}")
        return False
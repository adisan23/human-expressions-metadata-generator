import cv2

from mediapipe_utils.mediapipe_detector import (
    mediapipe_detector_init_detectors,
    mediapipe_detector_extract_pose_landmarks,
    mediapipe_detector_extract_hands_landmarks,
    mediapipe_detector_extract_face_landmarks,
)

from mediapipe_utils.mediapipe_gestures_analyser import (
    mediapipe_gestures_analyser_detect_gestures,
    mediapipe_gestures_analyser_format_gestures_to_text
)

from pipeline_utils.pipeline_helpers import (
    pipeline_helpers_analyser_create_output_file,
)

from pipeline_utils.pipeline_emotions_classifier import(
    pipeline_emotions_classifier_classify
)

from clip_utils.clip_detector import CLIPDetector





def pipeline_runner_process_frame(frame, detectors, clip_detector, debug_enabled, fps, frame_num):
    """
    Process a single frame:
    - Run MediaPipe detectors
    - Detect gestures
    - Get CLIP caption
    - Build metadata for this frame
    """
    pose = detectors["pose"]
    hands = detectors["hands"]
    face = detectors["face"]
    mp_pose = detectors["mp_pose"]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pose_results = pose.process(rgb)
    hands_results = hands.process(rgb)
    face_results = face.process(rgb)

    pose_landmarks = mediapipe_detector_extract_pose_landmarks(pose_results, mp_pose)
    hands_landmarks = mediapipe_detector_extract_hands_landmarks(hands_results)
    face_landmarks = mediapipe_detector_extract_face_landmarks(face_results)

    gestures = mediapipe_gestures_analyser_detect_gestures(pose_landmarks)
    pose_desc = mediapipe_gestures_analyser_format_gestures_to_text(gestures)

    clip_desc = clip_detector.get_description(frame)

    emotion = pipeline_emotions_classifier_classify(gestures, clip_desc)

    description = f"Mediapipe pose: {pose_desc}; CLIP: {clip_desc}; Emotion by classifier: {emotion.value}"
    timestamp = frame_num / fps

    if debug_enabled:
        return {
            "frame": frame_num,
            "timestamp": round(timestamp, 2),
            "pose_landmarks": pose_landmarks,
            "hand_landmarks": hands_landmarks,
            "face_landmarks": face_landmarks,
            "description": description
        }
    else:
        return {
            "frame": frame_num,
            "timestamp": round(timestamp, 2),
            "description": description
        }


def pipeline_runner_process_video(video_path, debug_enabled):
    """
    High-level orchestrator:
    - Opens video
    - Loops frames
    - Calls process_frame for each
    - Saves JSON to output folder
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"FPS: {fps} | Total Frames: {frame_count}")

        detectors = mediapipe_detector_init_detectors()
        clip_detector = CLIPDetector()

        metadata = []
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_metadata = pipeline_runner_process_frame(
                frame, detectors, clip_detector, debug_enabled, fps, frame_num
            )

       



            metadata.append(frame_metadata)

            frame_num += 1

            # Limit for testing, optional:
            # if frame_num >= 100:
            #     break

        cap.release()
        detectors["pose"].close()
        detectors["hands"].close()
        detectors["face"].close()

        pipeline_helpers_analyser_create_output_file(video_path, metadata, debug_enabled)

        return True

    except Exception as e:
        print(f"Error in pipeline_runner_process_video: {e}")
        return False

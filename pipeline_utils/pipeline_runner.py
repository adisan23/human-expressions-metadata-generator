import cv2
import os
import pathlib
import numpy as np
from yolo_utils.yolo_detector import YOLODetector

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

from pipeline_utils.pipeline_emotions_classifier import (
    pipeline_emotions_classifier_classify,
)

from clip_utils.clip_detector import CLIPDetector

from pdf_report_generator import generate_emotion_pdf

#Set Yolo Confidence
YOLO_CONFIDENCE = 0.7

#init Yolo detector
yolo_detector = YOLODetector(confidence=YOLO_CONFIDENCE)

def is_frame_similar(current_frame, last_frame, threshold=15.0):
    """
    Check if two frames are visually similar using pixel-wise absolute difference.
    """
    if last_frame is None:
        return False
    diff = cv2.absdiff(current_frame, last_frame)
    mean_diff = np.mean(diff)
    return mean_diff < threshold


def pipeline_runner_process_frame(frame, detectors, clip_detector, debug_enabled, fps, frame_num, frame_output_dir, save_frames):
   
    result = []
   
    pose = detectors["pose"]
    hands = detectors["hands"]
    face = detectors["face"]
    mp_pose = detectors["mp_pose"]

    person_id = 1 #the person recognised 

    cropped_frames = yolo_detector.crop_persons(frame)

    print(f"number of persons in frame {len(cropped_frames)}")

    if not cropped_frames:
        print(f"[Warning] No persons detected in frame {frame_num}")
        return [], None  

    for cropped_frame in cropped_frames:

        if save_frames:
            person_path = os.path.join(frame_output_dir, f"{frame_num}_person{person_id}.jpg")
            cv2.imwrite(person_path, cropped_frame)

        rgb = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)

        pose_results = pose.process(rgb)
        hands_results = hands.process(rgb)
        face_results = face.process(rgb)

        pose_landmarks = mediapipe_detector_extract_pose_landmarks(pose_results, mp_pose)
        hands_landmarks = mediapipe_detector_extract_hands_landmarks(hands_results)
        face_landmarks = mediapipe_detector_extract_face_landmarks(face_results)

        gestures = mediapipe_gestures_analyser_detect_gestures(pose_landmarks, face_landmarks)
        pose_desc = mediapipe_gestures_analyser_format_gestures_to_text(gestures)

        clip_desc = clip_detector.get_description(cropped_frame)

        emotions = pipeline_emotions_classifier_classify(gestures, clip_desc, use_llm=True)
        emotions_list = [e.value for e in emotions]
        description = f"Mediapipe pose: {pose_desc}; CLIP: {clip_desc}"

        timestamp = frame_num / fps

        result.append( {
            "person num": person_id,
            "frame": frame_num,
            "timestamp": round(timestamp, 2),
            "description": description,
            "emotions": emotions_list
        })

        if debug_enabled:
            result[-1].update({
                "pose_landmarks": pose_landmarks,
                "hand_landmarks": hands_landmarks,
                "face_landmarks": face_landmarks
            })

        person_id += 1 #increment number at the end

    return result, clip_desc


def pipeline_runner_process_video(video_path, debug_enabled, save_frames = False, generate_pdf_report = False):
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"FPS: {fps} | Total Frames: {frame_count}")

        #get the frame output director
        video_name = pathlib.Path(video_path).stem
        frame_output_dir = f"output/{video_name}"
        os.makedirs(frame_output_dir, exist_ok=True)


        detectors = mediapipe_detector_init_detectors()
        clip_detector = CLIPDetector()

        metadata = []
        frame_num = 0
        #last_clip_caption = None
        #last_frame = None
        frame_interval = int(fps)  # Process 1 frame per second
        

        while frame_num < frame_count:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                break

            #reuse_clip_caption = last_clip_caption if is_frame_similar(frame, last_frame) else None

            if save_frames:
                frame_path = os.path.join(frame_output_dir, f"{frame_num}.jpg")
                cv2.imwrite(frame_path, frame)

            frame_metadata, caption_used = pipeline_runner_process_frame(
                frame, detectors, clip_detector, debug_enabled, fps, frame_num, frame_output_dir, save_frames
            )

            #last_clip_caption = caption_used
            #last_frame = frame.copy()
            metadata.extend(frame_metadata)

            frame_num += frame_interval

        cap.release()
        detectors["pose"].close()
        detectors["hands"].close()
        detectors["face"].close()

        pipeline_helpers_analyser_create_output_file(video_path, metadata, debug_enabled)

        if generate_pdf_report:
            generate_emotion_pdf(metadata, frame_output_dir, video_title=video_name)

        return True

    except Exception as e:
        print(f"Error in pipeline_runner_process_video: {e}")
        return False


import os
import json




def pipeline_helpers_analyser_pipeline_helpers_analyser_append_metadata_debug(metadata, frame_num, timestamp, pose_landmarks, hands_landmarks, face_landmarks, description):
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

def pipeline_helpers_analyser_append_metadata(metadata, frame_num, timestamp,description):
    """
    Add one frame's metadata to the list.
    """
    metadata.append({
        "frame": frame_num,
        "timestamp": round(timestamp, 2),
        "description": description
    })

def pipeline_helpers_analyser_create_output_file(video_path, metadata, debug_enabled):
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

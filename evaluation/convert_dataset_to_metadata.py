import os
import json
import cv2

# RAVDESS emotion code to Ekman emotion label
emotion_code_map = {
    "01": "neutral",
    "02": "neutral",     # calm is considered neutral
    "03": "enjoyment",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

def generate_manual_metadata(video_path, output_path, emotion_label):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = int(fps)  # same as pipeline

    metadata = []
    frame_num = 0
    while frame_num < frame_count:
        timestamp = round(frame_num / fps, 2)
        metadata.append({
            "person num": 1,
            "frame": frame_num,
            "timestamp": timestamp,
            "emotions": [emotion_label]
        })
        frame_num += frame_interval

    cap.release()

    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved: {output_path}")

def process_folder(folder_path):
    output_folder = os.path.join(folder_path, "manual_metadata")
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(folder_path):
        if not file.lower().endswith((".mp4", ".avi", ".mov")):
            continue

        parts = file.split("-")
        if len(parts) < 3:
            print(f"Skipped: {file} (bad filename format)")
            continue

        emotion_code = parts[2]
        emotion = emotion_code_map.get(emotion_code)
        if not emotion:
            print(f"Skipped: {file} (unknown emotion code {emotion_code})")
            continue

        video_path = os.path.join(folder_path, file)
        base_name = os.path.splitext(file)[0]
        output_path = os.path.join(output_folder, f"{base_name}_metadata.json")

        generate_manual_metadata(video_path, output_path, emotion)

if __name__ == "__main__":
    folder = input("Enter the path to your video folder: ").strip()
    if os.path.isdir(folder):
        process_folder(folder)
        print("Manual metadata generation completed.")
    else:
        print("Invalid folder path.")

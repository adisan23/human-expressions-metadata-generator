# Human Expressions Metadata Generator

A pipeline for detecting and analysing human expressions and generating structured metadata from videos.

## Architecture

- **Person Detection:** YOLOv8 (`yolo_utils/`)
- **Landmark & Gesture Analysis:** MediaPipe Pose, Hands, and Face (`mediapipe_utils/`)
- **Scene/Expression Context:** CLIP (`clip_utils/`)
- **Reasoning & Classification:** Ollama / LLaMA (`llama_utils/`, `pipeline_utils/`)
- **UI & Reporting:** Tkinter desktop UI (`ui.py`) and PDF report export (`pdf_report_generator.py`)

## Requirements

- Python 3.10 (recommended: Anaconda)
- Ollama
- CUDA-enabled NVIDIA GPU recommended (falls back to CPU automatically, though significantly slower)

## Setup

1. Create and activate an environment using Anaconda:

   ```bash
   conda create -n expressions python=3.10
   conda activate expressions
   ```

2. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Install Ollama from [ollama.com/download](https://ollama.com/download).

## Running the Pipeline

Launch the Tkinter application:

```bash
python ui.py
```

## Limitations & Notes

- **Archived 2025 Prototype:** This repository is an archived MSc dissertation prototype and is no longer actively maintained.
- **1 FPS Sampling:** Videos are sampled at 1 frame per second.
- **No Cross-Frame Tracking:** Detections are processed per frame without cross-frame identity tracking.
- **Dataset Variability:** Accuracy can vary on subtle expression datasets such as RAVDESS.

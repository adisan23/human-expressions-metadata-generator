# Human Expressions Metadata Generator

A pipeline for detecting and analysing human expressions and generating structured metadata from videos.

## Requirements

- Python 3.10 (recommended: Anaconda)
- CUDA-enabled NVIDIA GPU
- Ollama

## Installation

1. Create environment using Anaconda:

   ```bash
   conda create -n expressions python=3.10
   conda activate expressions
   ```  

3. Install Python libraries:

   ```bash
   pip install -r requirements.txt
   ```

5. Install Ollama:

   Download and install from https://ollama.com/download

## Running the Pipeline

To launch the application, run the `ui.py` script:

```bash
python ui.py
```

## Caution

This pipeline is designed to run best on systems with **CUDA-enabled NVIDIA GPUs**.  
It will fall back to **CPU** automatically if a GPU is not available, but performance may be significantly slower..



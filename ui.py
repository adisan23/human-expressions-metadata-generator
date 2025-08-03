import tkinter as tk
import os
from tkinter import ttk
from tkinter import filedialog as fd
from tkinter import messagebox as mb
import threading
from pipeline_utils.pipeline_runner import pipeline_runner_process_video

root = tk.Tk()

# Debug variables
debug_enabled = tk.BooleanVar(value=False)
save_frames = tk.BooleanVar(value=False)
generate_pdf_report = tk.BooleanVar(value=False)

# Window config
root.title("Human Expression Metadata Generator")
root.resizable(False, False)
root.geometry('400x300')

# Store selected files
selected_files = []

# Function to select multiple video files
def select_file():
    filetypes = (
        ('Video files', '*.mp4 *.avi *.mov'),
    )

    filenames = fd.askopenfilenames(
        title='Select video files',
        initialdir='/',
        filetypes=filetypes)

    if filenames:
        global selected_files
        selected_files = list(filenames)
        file_label.config(text=f"{len(selected_files)} file(s) selected.")
        mb.showinfo(
            title='Files Selected',
            message="\n".join(os.path.basename(f) for f in selected_files[:5]) + 
                    ("\n..." if len(selected_files) > 5 else "")
        )

# Function to run processing thread
def run_processing():
    if not selected_files:
        mb.showerror("Error", "Please select at least one video file.")
        return

    thread = threading.Thread(target=process_thread)
    thread.start()

# Background processing logic
def process_thread():
    for video in selected_files:
        status_label.config(text=f"Processing {os.path.basename(video)}...")
        ext = os.path.splitext(video)[1].lower()
        if ext not in ['.mp4', '.avi', '.mov']:
            continue

        success = pipeline_runner_process_video(
            video, 
            debug_enabled.get(), 
            save_frames.get(), 
            generate_pdf_report.get()
        )

        if not success:
            status_label.config(text=f"Failed: {os.path.basename(video)}")
            mb.showerror("Error", f"Failed to process: {os.path.basename(video)}")
            return

    status_label.config(text="All videos processed.")
    mb.showinfo("Success", "All selected videos have been processed!")

# UI layout
ttk.Button(root, text='Select Video File(s)', command=select_file).pack(pady=10)

file_label = ttk.Label(root, text="No files selected", wraplength=380)
file_label.pack(pady=5)

ttk.Button(root, text='Process Video(s)', command=run_processing).pack(pady=10)

status_label = ttk.Label(root, text="", foreground="blue")
status_label.pack(pady=5)

ttk.Checkbutton(root, text="Debug mode", variable=debug_enabled).pack(pady=2)
ttk.Checkbutton(root, text="Save frames", variable=save_frames).pack(pady=2)
ttk.Checkbutton(root, text="Generate PDF Report", variable=generate_pdf_report).pack(pady=2)

root.mainloop()

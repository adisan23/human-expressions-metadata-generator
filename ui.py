import tkinter as tk
import os
from tkinter import ttk
from tkinter import filedialog as fd
from tkinter import messagebox as mb
from tkinter.messagebox import showinfo
import threading  
#from video_processor import pipeline_runner_process_video
from pipeline_utils.pipeline_runner import pipeline_runner_process_video

root = tk.Tk()

#debug variable, set it as false by default
debug_enabled = tk.BooleanVar(value=False)

#debug variable for saving frames and cropped images of people found by yolo while processing
save_frames = tk.BooleanVar(value=False)

#flag variable for generating PDF report in pipeline
generate_pdf_report = tk.BooleanVar(value=False)

# Create window 
root.title("Human Expression Metadata Generator")
root.resizable(False, False)
root.geometry('400x250')


# Variable to store selected file
selected_file = tk.StringVar()

# Functions
def select_file():
    filetypes = (
        ('VIdeo files', '*.mp4 *.avi *.mov'),
    )

    filename = fd.askopenfilename(
        title='Open a file',
        initialdir='/',
        filetypes=filetypes)

    if filename:
        selected_file.set(filename)
        mb.showinfo(
            title='Selected file',
            message =f'Selected: {filename}'
        )


def run_processing():
    video = selected_file.get()
    if not video:
        mb.showerror("Error", "Please select a video file first!")
        return
       # Use threading to avoid freezing the GUI

    ext = os.path.splitext(video)[1].lower()
    if ext not in ['.mp4', '.avi', '.mov']:
        mb.showerror("Invalid File", "Unsupported file type. Please select an MP4, AVI, or MOV video.")
        return

    thread = threading.Thread(target=process_thread, args=(video,))
    thread.start()
    
def process_thread(video):
    status_label.config(text="Processing...")
    success = pipeline_runner_process_video(video, debug_enabled.get(), save_frames.get(), generate_pdf_report.get())  # Call backend function (define this in main.py)
    if success:
        status_label.config(text="Done! Metadata saved to output.")
        mb.showinfo("Success", "Processing complete!")
    else:
        status_label.config(text="Error during processing.")
        mb.showerror("Error", "Something went wrong!")

# Open button
open_button = ttk.Button(root, text='Open a File', command=select_file)
open_button.pack(pady=10)

# Show selected file path
file_label = ttk.Label(root, textvariable=selected_file, wraplength=380)
file_label.pack(pady=5)

# Process Button
process_button = ttk.Button(root, text='Process Video', command=run_processing)
process_button.pack(pady=10)

# Status Label
status_label = ttk.Label(root, text="", foreground="blue")
status_label.pack(pady=5)

# Debug Checkbox
debug_checkbox = ttk.Checkbutton(root, text = "Debug mode", variable=debug_enabled, onvalue=True, offvalue=False)
debug_checkbox.pack(pady=5)

# Save Cropped Images Checkbox
save_frames_checkbox = ttk.Checkbutton(root, text = "Save frames", variable=save_frames, onvalue=True, offvalue=False)
save_frames_checkbox.pack(pady=5)

# Generate PDF Report Checkbox
generate_pdf_report_checkbox = ttk.Checkbutton(root, text = "Generate PDF Report", variable=generate_pdf_report, onvalue=True, offvalue=False)
generate_pdf_report_checkbox.pack(pady=5)

root.mainloop()


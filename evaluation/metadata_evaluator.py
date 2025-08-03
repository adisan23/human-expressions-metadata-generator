import os
import json
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

ALL_EMOTIONS = ["neutral", "enjoyment", "sadness", "anger", "fear", "disgust", "surprise"]

# Create evaluation output directory
OUTPUT_DIR = os.path.join(os.getcwd(), "evaluation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_metadata(path):
    with open(path, 'r') as f:
        data = json.load(f)
    indexed = defaultdict(set)
    for entry in data:
        key = (entry["frame"], entry["person num"])
        indexed[key] = set(entry["emotions"])
    return indexed

def evaluate(auto_data, manual_data):
    all_keys = set(auto_data.keys()).union(set(manual_data.keys()))
    exact_matches = 0
    partial_matches = 0
    correctness_log = []
    confusion_pairs = []

    for key in all_keys:
        auto_emotions = auto_data.get(key, set())
        manual_emotions = manual_data.get(key, set())

        match_type = "Miss"
        if auto_emotions == manual_emotions:
            exact_matches += 1
            match_type = "Exact"
        elif auto_emotions & manual_emotions:
            partial_matches += 1
            match_type = "Partial"

        for expected in manual_emotions:
            if expected in ALL_EMOTIONS:
                matched_pred = expected if expected in auto_emotions else (
                    next(iter(auto_emotions), "none") if auto_emotions else "none"
                )
                confusion_pairs.append((expected, matched_pred))
        if not manual_emotions:
            confusion_pairs.append(("none", next(iter(auto_emotions), "none") if auto_emotions else "none"))

        correctness_log.append((key, list(auto_emotions), list(manual_emotions), match_type))

    completeness_score = len(set(auto_data.keys()) & set(manual_data.keys())) / max(len(manual_data), 1)

    return {
        "total": len(all_keys),
        "exact": exact_matches,
        "partial": partial_matches,
        "misses": len(all_keys) - exact_matches - partial_matches,
        "completeness": round(completeness_score, 2),
        "log": correctness_log,
        "confusion": confusion_pairs
    }

def plot_confusion_and_metrics(confusion_data, title="Confusion Matrix", out_prefix="results"):
    if not confusion_data:
        return

    filtered_pairs = [(true, pred) for true, pred in confusion_data
                      if true in ALL_EMOTIONS and pred in ALL_EMOTIONS]

    if not filtered_pairs:
        print("No valid emotion pairs to plot.")
        return

    y_true, y_pred = zip(*filtered_pairs)

    cm = confusion_matrix(y_true, y_pred, labels=ALL_EMOTIONS)
    disp = ConfusionMatrixDisplay(cm, display_labels=ALL_EMOTIONS)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", values_format='d')
    plt.title(title)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{out_prefix}_confusion_matrix.png"))
    plt.show()

    report_dict = classification_report(y_true, y_pred, labels=ALL_EMOTIONS, output_dict=True, zero_division=0)
    report_txt = classification_report(y_true, y_pred, labels=ALL_EMOTIONS, zero_division=0)

    with open(os.path.join(OUTPUT_DIR, f"{out_prefix}_classification_report.txt"), "w") as f:
        f.write(report_txt)

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(OUTPUT_DIR, f"{out_prefix}_classification_report.csv"), index=True)

    if "f1-score" in report_df.columns:
        f1s = report_df.loc[ALL_EMOTIONS, "f1-score"]
        plt.figure(figsize=(8, 5))
        f1s.plot(kind='bar', color='skyblue')
        plt.ylim(0, 1)
        plt.title("F1 Score per Emotion")
        plt.ylabel("F1 Score")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{out_prefix}_f1_scores.png"))
        plt.show()

class MetadataEvaluatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Metadata Evaluator")

        frame = tk.Frame(root, padx=20, pady=20)
        frame.pack()

        tk.Label(frame, text="Select Evaluation Mode").pack()

        tk.Button(frame, text="Compare Two Metadata Files", command=self.compare_files).pack(pady=5)
        tk.Button(frame, text="Compare All Metadata in Folders", command=self.compare_folders).pack(pady=5)

    def compare_files(self):
        auto = filedialog.askopenfilename(title="Select Generated Metadata")
        manual = filedialog.askopenfilename(title="Select Manual Metadata")
        if not auto or not manual:
            return

        auto_data = load_metadata(auto)
        manual_data = load_metadata(manual)
        results = evaluate(auto_data, manual_data)

        self.display_results(results, f"File: {os.path.basename(auto)} vs {os.path.basename(manual)}", out_prefix="file_eval")

    def compare_folders(self):
        auto_folder = filedialog.askdirectory(title="Select Generated Metadata Folder")
        manual_folder = filedialog.askdirectory(title="Select Manual Metadata Folder")
        if not auto_folder or not manual_folder:
            return

        summary = []
        overall_confusion = []

        for file in os.listdir(manual_folder):
            if not file.endswith("_metadata.json"):
                continue
            auto_file = os.path.join(auto_folder, file)
            manual_file = os.path.join(manual_folder, file)
            if not os.path.exists(auto_file):
                print(f"Skipped: {file} (no matching auto file)")
                continue

            auto_data = load_metadata(auto_file)
            manual_data = load_metadata(manual_file)
            result = evaluate(auto_data, manual_data)
            result["file"] = file
            summary.append(result)
            overall_confusion.extend(result["confusion"])

        df = pd.DataFrame([
            {
                "File": r["file"],
                "Total": r["total"],
                "Exact": r["exact"],
                "Partial": r["partial"],
                "Misses": r["misses"],
                "Completeness": r["completeness"]
            } for r in summary
        ])
        out_csv = os.path.join(OUTPUT_DIR, "batch_evaluation_summary.csv")
        df.to_csv(out_csv, index=False)

        plot_confusion_and_metrics(overall_confusion, title="Overall Confusion Matrix", out_prefix="batch")
        messagebox.showinfo("Batch Evaluation", f"Evaluated {len(summary)} files.\nSummary saved to:\n{out_csv}")

    def display_results(self, results, context_title="Evaluation Results", out_prefix="results"):
        msg = (
            f"{context_title}\n\n"
            f"Total Comparisons: {results['total']}\n"
            f"Exact Matches: {results['exact']}\n"
            f"Partial Matches: {results['partial']}\n"
            f"Misses: {results['misses']}\n"
            f"Completeness Score: {results['completeness']}"
        )
        messagebox.showinfo("Results", msg)
        plot_confusion_and_metrics(results["confusion"], out_prefix=out_prefix)

if __name__ == "__main__":
    root = tk.Tk()
    app = MetadataEvaluatorApp(root)
    root.mainloop()

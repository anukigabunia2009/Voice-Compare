"""
compare_voices_gui.py

A small Tkinter front-end for compare_voices.py.
Put this file in the SAME folder as compare_voices.py and run it:

    python compare_voices_gui.py

To build a Windows executable, see the PyInstaller command in the
accompanying notes.

compare_voices.py is imported as-is and is not modified.
"""

import json
import multiprocessing
import os
import queue
import sys
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import Voice_Compare as cv

AUDIO_TYPES = [
    ("Audio files", "*.wav *.mp3 *.flac *.ogg"),
    ("All files", "*.*"),
]

LABEL_A = "Your take"
LABEL_B = "Character reference"


# ----------------------------------------------------------------------
# Output capture
# ----------------------------------------------------------------------
# In a windowed (no console) executable, sys.stdout / sys.stderr don't
# exist, so anything that prints or warns would have nowhere to go. This
# sends all of it into a queue that the GUI shows in its log box.

class QueueWriter:
    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(("log", text))

    def flush(self):
        pass

    def isatty(self):
        return False


# ----------------------------------------------------------------------
# The analysis pipeline (same steps and report format as the __main__
# block in compare_voices.py)
# ----------------------------------------------------------------------

def run_analysis(your_file, reference_file, out_path):
    print("Analyzing your take...")
    report_a = cv.analyze_file(your_file)

    print("Analyzing reference...")
    report_b = cv.analyze_file(reference_file)

    print("Computing overall voice similarity (speaker embedding)...")
    speaker_similarity = cv.compute_speaker_similarity(your_file, reference_file)

    print("Aligning...")
    aligned = cv.align_contours(report_a, report_b)

    print("Comparing...")
    diff = cv.compare_reports(report_a, report_b, label_a=LABEL_A, label_b=LABEL_B)

    payload = cv.build_summary_payload(report_a, report_b, diff, aligned,
                                       speaker_similarity=speaker_similarity,
                                       label_a=LABEL_A, label_b=LABEL_B)

    plain_report = cv.build_plain_report(diff, label_a=LABEL_A, label_b=LABEL_B)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("VOICE COMPARISON REPORT\n")
        f.write(f"{LABEL_A} vs. {LABEL_B}\n")
        f.write("=" * 60 + "\n\n")

        f.write("OVERALL VOICE SIMILARITY (AI speaker-embedding score)\n")
        f.write("-" * 60 + "\n")
        f.write(cv.interpret_similarity(speaker_similarity) + "\n")
        f.write("(This is one holistic score from a neural speaker-ID model -- \n"
                " it doesn't break down into sub-reasons. The metrics below \n"
                " are what explain WHY the voices sound similar or different.)\n\n")

        f.write("METRIC EXPLANATIONS AND DIFFERENCES (built-in, free)\n")
        f.write("-" * 60 + "\n")
        f.write(plain_report + "\n\n")

        f.write("RAW DATA (for reference / re-processing)\n")
        f.write("-" * 60 + "\n")
        f.write(json.dumps(payload, indent=2, default=str))

    print(f"\nDone! Full report written to {out_path}")


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------

class App(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=12)
        self.master = master
        self.q = queue.Queue()

        self.your_var = tk.StringVar()
        self.ref_var = tk.StringVar()
        self.out_var = tk.StringVar()

        master.title("Voice Compare")
        master.minsize(560, 380)
        self.grid(sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(4, weight=1)

        self._add_row(0, "Your take:", self.your_var, self.pick_your)
        self._add_row(1, "Reference:", self.ref_var, self.pick_ref)
        self._add_row(2, "Output file:", self.out_var, self.pick_out)

        self.analyze_btn = ttk.Button(self, text="Analyze", command=self.start)
        self.analyze_btn.grid(row=3, column=0, columnspan=3, pady=10)

        log_frame = ttk.Frame(self)
        log_frame.grid(row=4, column=0, columnspan=3, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(log_frame, height=10, wrap="word", state="disabled")
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log["yscrollcommand"] = scroll.set

        self.after(100, self.poll)

    def _add_row(self, row, text, var, command):
        ttk.Label(self, text=text).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(self, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6)
        ttk.Button(self, text="Browse...", command=command).grid(row=row, column=2)

    # --- file pickers ---
    def pick_your(self):
        p = filedialog.askopenfilename(title="Choose your take", filetypes=AUDIO_TYPES)
        if p:
            self.your_var.set(p)

    def pick_ref(self):
        p = filedialog.askopenfilename(title="Choose the reference", filetypes=AUDIO_TYPES)
        if p:
            self.ref_var.set(p)

    def pick_out(self):
        p = filedialog.asksaveasfilename(
            title="Save report as", defaultextension=".txt",
            initialfile="voice_comparison_report.txt",
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")])
        if p:
            self.out_var.set(p)

    # --- running ---
    def start(self):
        your, ref, out = (v.get().strip() for v in (self.your_var, self.ref_var, self.out_var))
        if not (your and ref and out):
            messagebox.showwarning("Missing information",
                                   "Please choose your take, the reference, and the output file.")
            return
        for p in (your, ref):
            if not os.path.isfile(p):
                messagebox.showerror("File not found", f"Cannot find:\n{p}")
                return

        self.analyze_btn.config(state="disabled")
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")
        threading.Thread(target=self.worker, args=(your, ref, out), daemon=True).start()

    def worker(self, your, ref, out):
        try:
            run_analysis(your, ref, out)
            self.q.put(("done", out))
        except Exception:
            self.q.put(("log", "\n" + traceback.format_exc()))
            self.q.put(("error", "The analysis failed. See the log for details."))

    def poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "log":
                    self.log.config(state="normal")
                    self.log.insert("end", data)
                    self.log.see("end")
                    self.log.config(state="disabled")
                elif kind == "done":
                    self.analyze_btn.config(state="normal")
                    messagebox.showinfo("Finished", f"Report saved to:\n{data}")
                elif kind == "error":
                    self.analyze_btn.config(state="normal")
                    messagebox.showerror("Error", data)
        except queue.Empty:
            pass
        self.after(100, self.poll)


def main():
    root = tk.Tk()
    app = App(root)
    # Route print()/warnings into the log box (needed for windowed .exe).
    sys.stdout = sys.stderr = QueueWriter(app.q)
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

# Voice Compare

A tool for comparing a performer's voice to a target voice.

Voice Compare takes a performer's recording and a reference recording of the
same line, measures how they differ, and writes a plain-language report. It
was built for voice actors and impressionists who want to find out *where* a
take differs from a character's voice instead of relying on their own ears.

Described in the accompanying paper: see [Paper](#paper) below.

The report contains:

- An optional overall **voice-similarity score** from a pretrained
  speaker-embedding model (Resemblyzer). This is one holistic number and does
  not explain itself.
- A **metric-by-metric comparison** that helps explain the difference: average
  pitch, pitch variation, brightness, spectral tilt, vocal fry (rough
  heuristic), breathiness (HNR), formants F1-F3, jitter and shimmer.
- The **8 moments with the largest pitch deviation**, found by aligning the
  two recordings in time (DTW on MFCCs), so the same word is compared with the
  same word even if the pacing differs.
- The raw data as JSON at the end of the report.

## Important: what to record

Both recordings should say **the same words**. The time alignment and the
"largest pitch differences" depend on it, and the other measurements are also
fairer to compare that way. Small timing differences are fine. Use clean
recordings with little background noise; microphone, room and processing all
affect the numbers (see [Limitations](#limitations)).

## Option 1: Use the ready-made program (Windows)

1. Open the
   [Releases page](https://github.com/anukigabunia2009/Voice-Compare/releases)
   and download `VoiceCompare.exe`.
2. Double-click it. The window can take 10-30 seconds to appear, so please
   wait and do not click it repeatedly.
3. Click **Browse...** next to *Your take* and choose your recording.
4. Click **Browse...** next to *Reference* and choose the reference recording.
5. Click **Browse...** next to *Output file* and choose where to save the
   report (a `.txt` file).
6. Click **Analyze**. A log shows progress. When finished, a message tells you
   where the report was saved. Open it with Notepad or any text editor.

Notes:

- Windows may show "Windows protected your PC" because the program is not
  code-signed. Click **More info**, then **Run anyway**. Some antivirus
  programs also falsely flag programs built with PyInstaller.
- Best results with `.wav` files. `.flac` and `.ogg` also work. For `.mp3`,
  if loading fails, convert the file to `.wav` first.
- Windows only. On Mac or Linux, run from source (Option 2).

## Option 2: Run from source

Requires Python 3.9 or newer (3.10-3.12 recommended).

```
git clone https://github.com/anukigabunia2009/Voice-Compare.git
cd Voice-Compare
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe Voice_Compare_GUI.py
```

On Mac or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

You do not need to "activate" the virtual environment; calling its Python
directly (as above) works the same and avoids PowerShell's script-execution
restrictions.

### Optional: install the voice-similarity score

The overall similarity score uses Resemblyzer. Its dependency on the original
`webrtcvad` package can cause installation to fail on Windows because pip tries
to compile native code with Microsoft Visual C++. The project uses
`webrtcvad-wheels` instead, which provides prebuilt binaries.

Install the optional similarity component separately:

```
.venv\Scripts\python.exe -m pip install torch
.venv\Scripts\python.exe -m pip install --no-deps resemblyzer
```

The `--no-deps` option is intentional: it prevents pip from trying to install
the original `webrtcvad` dependency. The `webrtcvad-wheels` package is already
installed through `requirements.txt` and provides the compatible module.

If you skip this optional step, the rest of Voice Compare still works; the
report simply omits the overall similarity score.

### Command-line use (no GUI)

Edit the two filenames at the bottom of `Voice_Compare.py`
(`your_file` and `reference_file`), then run:

```
.venv\Scripts\python.exe Voice_Compare.py
```

The report is written to `voice_comparison_report.txt`.

## Building the executable yourself

1. Create the virtual environment and install the build dependencies,
   including PyInstaller:

   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements-build.txt
   ```

   To include the optional voice-similarity score in the executable, also
   install its dependencies before building:

   ```
   .venv\Scripts\python.exe -m pip install torch
   .venv\Scripts\python.exe -m pip install --no-deps resemblyzer
   ```

2. Double-click `build_exe.bat`, or run its command from a terminal in the
   project folder. The result is `dist\VoiceCompare.exe`.

The file will be large (hundreds of MB) because it contains Python, librosa
and the speaker model. That is expected.

If the executable crashes with "No module named ...", rebuild with
`--collect-all <that package>` or `--hidden-import <that module>` added to
the command in `build_exe.bat`. To see errors, temporarily remove
`--windowed` from the command so a console window opens.

## How the files fit together

| File | Purpose |
| --- | --- |
| `Voice_Compare.py` | The analysis code: feature extraction, alignment, comparison, report text. |
| `Voice_Compare_GUI.py` | The window. Imports `Voice_Compare` and runs the same pipeline. |
| `requirements.txt` | Python packages needed to run from source. |
| `requirements-build.txt` | The same, plus PyInstaller, for building the executable. |
| `build_exe.bat` | One-click executable build (Windows). |
| `CITATION.cff` | Citation metadata (GitHub shows a "Cite this repository" button). |
| `docs/` | The accompanying paper. |

Note: the report-writing steps exist in two places, in the `__main__` block of
`Voice_Compare.py` and in `run_analysis()` in `Voice_Compare_GUI.py`. If you
change the report format, change both.

## Limitations

These are discussed in more detail in the paper. In short:

- The tool has so far been used by one performer on one line (two takes) and
  has **not been validated against human listeners**. The thresholds for
  "higher / lower / about the same" were chosen subjectively.
- The vocal-fry percentage is a rough heuristic, not a validated detector.
- A metric showing 0 can mean "none detected" or "could not be analyzed"; the
  tool does not distinguish the two.
- It compares *recordings*, not just voices: microphone, distance, room, noise
  and processing (for example, a broadcast-mixed reference versus a home
  recording) affect brightness, breathiness and the similarity score.
- The similarity score comes from a speaker-recognition model. It reflects a
  person's whole vocal identity, which an impressionist cannot fully change,
  and the model is documented to work best on English speech. Treat it as a
  rough headline number, most useful for comparing your own takes with each
  other.
- Accent and the vowels spoken influence formants, so some differences may
  come from pronunciation rather than the impression itself.
- The tool describes differences but does not say whether they matter for the
  character or how to change them. Use it to decide *what to listen for*.

## Paper

Gabunia, A. (2026). *Voice Compare: A Tool for Comparing a Performer's Voice
to a Target Voice.* The PDF is in the [`docs`](docs) folder.

DOI: _to be added once the paper is archived._

## Author

Anuki Gabunia.

## Contributor

Dimitri Svanadze - Help with software development,
implementation and integration.

## License

GPL-3.0 licensed.
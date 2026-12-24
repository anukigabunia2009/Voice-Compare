import json

import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call


def compute_spectral_tilt(segment_y, sr):
    n_fft = 2048
    if len(segment_y) < n_fft:
        return 0.0

    spec = np.abs(librosa.stft(segment_y, n_fft=n_fft))
    mag = np.mean(spec, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    mask = (freqs > 50) & (freqs < 8000) & (mag > 0)
    if np.sum(mask) < 10:
        return 0.0

    log_mag_db = 20 * np.log10(mag[mask] + 1e-10)
    log_freq = np.log2(freqs[mask])

    slope, _ = np.polyfit(log_freq, log_mag_db, 1)
    return float(slope)


def estimate_vocal_fry_pct(f0, voiced_flag, sr, hop_length=512):
    if f0 is None or voiced_flag is None:
        return 0.0

    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    if len(voiced_f0) < 5:
        return 0.0

    low_range = (voiced_f0 > 40) & (voiced_f0 < 80)
    if np.sum(low_range) < 3:
        return float(np.mean(low_range) * 100)

    diffs = np.abs(np.diff(voiced_f0))
    irregular = diffs > (0.15 * voiced_f0[:-1])
    fry_frames = low_range[:-1] & irregular

    return float(np.mean(fry_frames) * 100)


def analyze_file(filename, frame_hop_s=0.02):
    y, sr = librosa.load(filename, sr=None)

    y, _ = librosa.effects.trim(y, top_db=30)
    duration = librosa.get_duration(y=y, sr=sr)

    hop_length = int(frame_hop_s * sr)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('E7'),
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    n_frames = min(len(times), mfcc.shape[1])
    times, f0, voiced_flag, mfcc = times[:n_frames], f0[:n_frames], voiced_flag[:n_frames], mfcc[:, :n_frames]

    voiced_pct = float(np.mean(voiced_flag)) * 100 if voiced_flag is not None else 0.0
    valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    pitch_mean = float(np.mean(valid_f0)) if len(valid_f0) else 0.0
    pitch_std = float(np.std(valid_f0)) if len(valid_f0) else 0.0

    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = float(np.mean(sc))

    tilt = compute_spectral_tilt(y, sr)

    fry_pct = estimate_vocal_fry_pct(f0, voiced_flag, sr)

    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)

    try:
        formant = sound.to_formant_burg(time_step=0.02)
        f1s, f2s, f3s = [], [], []
        for t in np.arange(0, sound.duration, 0.02):
            f1v = formant.get_value_at_time(1, t)
            f2v = formant.get_value_at_time(2, t)
            f3v = formant.get_value_at_time(3, t)
            if f1v and 90 < f1v < 1200:
                f1s.append(f1v)
            if f2v and 400 < f2v < 3000:
                f2s.append(f2v)
            if f3v and 2000 < f3v < 4000:
                f3s.append(f3v)
        formants = {
            "F1": float(np.mean(f1s)) if f1s else 0.0,
            "F2": float(np.mean(f2s)) if f2s else 0.0,
            "F3": float(np.mean(f3s)) if f3s else 0.0,
        }
    except Exception:
        formants = {"F1": 0.0, "F2": 0.0, "F3": 0.0}

    try:
        hnr = sound.to_harmonicity_cc(time_step=0.02)
        hnr_mean = float(call(hnr, "Get mean", 0, 0))
    except Exception:
        hnr_mean = 0.0

    try:
        pitch_obj = call(sound, "To Pitch", 0.0, 75.0, 600.0)
        point_process = call([sound, pitch_obj], "To PointProcess (cc)")
        jitter = float(call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        shimmer = float(call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except Exception:
        jitter, shimmer = 0.0, 0.0

    return {
        "filename": filename,
        "duration_s": duration,
        "pitch_contour": {"times": times, "f0": f0, "voiced": voiced_flag, "mfcc": mfcc},
        "pitch_mean_hz": pitch_mean,
        "pitch_std_hz": pitch_std,
        "voiced_pct": voiced_pct,
        "spectral_centroid_hz": centroid_mean,
        "spectral_tilt_db_per_oct": tilt,
        "vocal_fry_pct_heuristic": fry_pct,
        "formants": formants,
        "hnr_db": hnr_mean,
        "jitter": jitter,
        "shimmer": shimmer,
    }


def align_contours(report_a, report_b):
    mfcc_a = report_a["pitch_contour"]["mfcc"]
    mfcc_b = report_b["pitch_contour"]["mfcc"]

    D, wp = librosa.sequence.dtw(X=mfcc_a, Y=mfcc_b, metric="cosine")
    wp = wp[::-1]

    dedup_wp = [wp[0]]
    for ia, ib in wp[1:]:
        pia, pib = dedup_wp[-1]
        if ia == pia or ib == pib:
            continue
        dedup_wp.append((ia, ib))

    f0_a = report_a["pitch_contour"]["f0"]
    f0_b = report_b["pitch_contour"]["f0"]
    voiced_a = report_a["pitch_contour"]["voiced"]
    voiced_b = report_b["pitch_contour"]["voiced"]
    times_a = report_a["pitch_contour"]["times"]
    times_b = report_b["pitch_contour"]["times"]

    aligned = []
    for ia, ib in dedup_wp:
        va, vb = f0_a[ia], f0_b[ib]
        va_voiced = bool(voiced_a[ia]) and not np.isnan(va)
        vb_voiced = bool(voiced_b[ib]) and not np.isnan(vb)
        if va_voiced and vb_voiced and va > 0 and vb > 0:
            cents_diff = 1200 * np.log2(va / vb)
            aligned.append({
                "time_a_s": float(times_a[ia]),
                "time_b_s": float(times_b[ib]),
                "f0_a_hz": float(va),
                "f0_b_hz": float(vb),
                "cents_diff": float(cents_diff),
                "semitone_diff": float(cents_diff / 100),
            })

    return aligned


def summarize_pitch_moments(aligned, n_worst=5):
    if not aligned:
        return []
    ranked = sorted(aligned, key=lambda d: abs(d["cents_diff"]), reverse=True)
    return ranked[:n_worst]


_voice_encoder = None


def _get_voice_encoder():
    global _voice_encoder
    if _voice_encoder is None:
        from resemblyzer import VoiceEncoder
        _voice_encoder = VoiceEncoder()
    return _voice_encoder


def compute_speaker_similarity(file_a, file_b):
    try:
        from resemblyzer import preprocess_wav
    except ImportError:
        print("(Optional: 'pip install resemblyzer' to also get an overall "
              "AI voice-similarity score. Skipping for now.)")
        return None

    encoder = _get_voice_encoder()
    wav_a = preprocess_wav(file_a)
    wav_b = preprocess_wav(file_b)
    embedding_a = encoder.embed_utterance(wav_a)
    embedding_b = encoder.embed_utterance(wav_b)

    return float(np.dot(embedding_a, embedding_b))


def interpret_similarity(score):
    if score is None:
        return "Not available (install 'resemblyzer' to enable this score)."
    if score >= 0.85:
        return f"Very similar overall voice ({score:.2f}) -- would likely read as the same speaker."
    if score >= 0.70:
        return f"Fairly similar overall voice ({score:.2f}) -- close, but a listener could probably tell them apart."
    if score >= 0.50:
        return f"Somewhat different overall voice ({score:.2f}) -- a noticeable difference in overall vocal identity."
    return f"Quite different overall voice ({score:.2f}) -- these would likely read as clearly different speakers."


def _direction(delta, higher_word, lower_word, threshold=0):
    if delta > threshold:
        return higher_word
    if delta < -threshold:
        return lower_word
    return "about the same"


def compare_reports(report_a, report_b, label_a="Your take", label_b="Reference"):
    d = {}

    d["pitch_mean_hz"] = {
        "a": report_a["pitch_mean_hz"], "b": report_b["pitch_mean_hz"],
        "delta_hz": report_a["pitch_mean_hz"] - report_b["pitch_mean_hz"],
        "delta_cents": 1200 * np.log2(report_a["pitch_mean_hz"] / report_b["pitch_mean_hz"])
            if report_a["pitch_mean_hz"] > 0 and report_b["pitch_mean_hz"] > 0 else 0,
        "delta_semitones": 12 * np.log2(report_a["pitch_mean_hz"] / report_b["pitch_mean_hz"])
            if report_a["pitch_mean_hz"] > 0 and report_b["pitch_mean_hz"] > 0 else 0,
        "direction": _direction(report_a["pitch_mean_hz"] - report_b["pitch_mean_hz"],
                                 f"{label_a} is higher-pitched", f"{label_a} is lower-pitched", 3),
    }

    d["pitch_variation"] = {
        "a": report_a["pitch_std_hz"], "b": report_b["pitch_std_hz"],
        "delta_hz": report_a["pitch_std_hz"] - report_b["pitch_std_hz"],
        "direction": _direction(report_a["pitch_std_hz"] - report_b["pitch_std_hz"],
                                 f"{label_a} has more pitch variation (more expressive/sing-song)",
                                 f"{label_a} is more monotone", 5),
    }

    d["brightness_centroid_hz"] = {
        "a": report_a["spectral_centroid_hz"], "b": report_b["spectral_centroid_hz"],
        "delta_hz": report_a["spectral_centroid_hz"] - report_b["spectral_centroid_hz"],
        "direction": _direction(report_a["spectral_centroid_hz"] - report_b["spectral_centroid_hz"],
                                 f"{label_a} sounds brighter/sharper", f"{label_a} sounds darker/muffled", 100),
    }

    d["spectral_tilt"] = {
        "a": report_a["spectral_tilt_db_per_oct"], "b": report_b["spectral_tilt_db_per_oct"],
        "delta": report_a["spectral_tilt_db_per_oct"] - report_b["spectral_tilt_db_per_oct"],
        "direction": _direction(report_a["spectral_tilt_db_per_oct"] - report_b["spectral_tilt_db_per_oct"],
                                 f"{label_a} has more high-frequency energy (thinner/brighter tone)",
                                 f"{label_a} has more low-frequency energy (warmer/darker tone)", 1),
    }

    d["vocal_fry_pct"] = {
        "a": report_a["vocal_fry_pct_heuristic"], "b": report_b["vocal_fry_pct_heuristic"],
        "delta_pct": report_a["vocal_fry_pct_heuristic"] - report_b["vocal_fry_pct_heuristic"],
        "direction": _direction(report_a["vocal_fry_pct_heuristic"] - report_b["vocal_fry_pct_heuristic"],
                                 f"{label_a} uses more creak/fry", f"{label_a} uses less creak/fry", 5),
    }

    d["breathiness_hnr_db"] = {
        "a": report_a["hnr_db"], "b": report_b["hnr_db"],
        "delta_db": report_a["hnr_db"] - report_b["hnr_db"],
        "direction": _direction(report_a["hnr_db"] - report_b["hnr_db"],
                                 f"{label_a} sounds clearer/less breathy", f"{label_a} sounds more breathy/raspy", 1),
    }

    for f in ("F1", "F2", "F3"):
        d[f"formant_{f}"] = {
            "a": report_a["formants"][f], "b": report_b["formants"][f],
            "delta_hz": report_a["formants"][f] - report_b["formants"][f],
        }

    d["jitter"] = {"a": report_a["jitter"], "b": report_b["jitter"],
                   "delta": report_a["jitter"] - report_b["jitter"]}
    d["shimmer"] = {"a": report_a["shimmer"], "b": report_b["shimmer"],
                     "delta": report_a["shimmer"] - report_b["shimmer"]}

    return d


METRIC_EXPLANATIONS = {
    "pitch_mean_hz": "Pitch is how high or low the voice sits on average.",
    "pitch_variation": "Pitch variation is how much the pitch moves up and down "
                        "-- more movement usually reads as more expressive/animated, "
                        "less movement reads as flatter or more monotone.",
    "brightness_centroid_hz": "Brightness is roughly how sharp/forward vs. soft/dull "
                               "the tone sounds, based on where the sound's energy is "
                               "concentrated in the frequency range.",
    "spectral_tilt": "Tilt describes the overall balance between low and high "
                      "frequencies -- a voice can lean warm/dark (bass-heavy) or "
                      "bright/thin (treble-heavy).",
    "vocal_fry_pct": "Fry is that low creaky/crackly quality some voices add, often "
                      "at the end of sentences (this is a rough estimate, not exact).",
    "breathiness_hnr_db": "This measures how much clean tone vs. breathy/raspy noise "
                           "is in the voice -- higher means clearer, lower means breathier.",
    "formant_F1": "F1 relates to how open or closed the mouth/jaw is while speaking.",
    "formant_F2": "F2 relates to how forward or back the tongue is positioned.",
    "formant_F3": "F3 contributes to the overall brightness/character of the timbre.",
    "jitter": "Jitter measures tiny cycle-to-cycle pitch instability -- higher can "
              "sound rougher or more strained.",
    "shimmer": "Shimmer measures tiny cycle-to-cycle loudness instability -- higher "
               "can sound rougher or less controlled.",
}

GENERIC_DIRECTIONS = {
    "formant_F1": ("has the mouth more open", "has the mouth more closed"),
    "formant_F2": ("has the tongue more forward", "has the tongue more back"),
    "formant_F3": ("has a brighter resonance", "has a darker resonance"),
    "jitter": ("has more pitch roughness/instability", "has steadier pitch"),
    "shimmer": ("has more loudness roughness/instability", "has steadier loudness"),
}


def _get_delta(entry):
    for k in ("delta_hz", "delta_pct", "delta_db", "delta", "delta_semitones"):
        if k in entry:
            return entry[k]
    return 0


def build_plain_report(diff, label_a="Your take", label_b="Reference"):
    lines = []
    for key, entry in diff.items():
        explanation = METRIC_EXPLANATIONS.get(key, "")
        direction = entry.get("direction")
        if direction is None and key in GENERIC_DIRECTIONS:
            higher, lower = GENERIC_DIRECTIONS[key]
            direction = _direction(_get_delta(entry), f"{label_a} {higher}", f"{label_a} {lower}")
        direction = direction or "no clear difference"
        label = key.replace("_", " ")
        lines.append(f"- {label}: {explanation}\n  -> {direction}")
    return "\n".join(lines)


def build_summary_payload(report_a, report_b, diff, aligned, speaker_similarity=None,
                           label_a="Your take", label_b="Reference"):
    return {
        "label_a": label_a,
        "label_b": label_b,
        "duration_a_s": round(report_a["duration_s"], 2),
        "duration_b_s": round(report_b["duration_s"], 2),
        "overall_voice_similarity": {
            "cosine_score_0_to_1": speaker_similarity,
            "interpretation": interpret_similarity(speaker_similarity),
        },
        "comparison": diff,
        "worst_pitch_moments": summarize_pitch_moments(aligned, n_worst=8),
    }


if __name__ == "__main__":
    your_file = "your_voice.wav"
    reference_file = "character_reference.wav"
    label_a, label_b = "Your take", "Character reference"
    out_path = "voice_comparison_report.txt"

    print("Analyzing your take...")
    report_a = analyze_file(your_file)

    print("Analyzing reference...")
    report_b = analyze_file(reference_file)

    print("Computing overall voice similarity (speaker embedding)...")
    speaker_similarity = compute_speaker_similarity(your_file, reference_file)

    print("Aligning...")
    aligned = align_contours(report_a, report_b)

    print("Comparing...")
    diff = compare_reports(report_a, report_b, label_a=label_a, label_b=label_b)

    payload = build_summary_payload(report_a, report_b, diff, aligned,
                                     speaker_similarity=speaker_similarity,
                                     label_a=label_a, label_b=label_b)

    plain_report = build_plain_report(diff, label_a=label_a, label_b=label_b)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("VOICE COMPARISON REPORT\n")
        f.write(f"{label_a} vs. {label_b}\n")
        f.write("=" * 60 + "\n\n")

        f.write("OVERALL VOICE SIMILARITY (AI speaker-embedding score)\n")
        f.write("-" * 60 + "\n")
        f.write(interpret_similarity(speaker_similarity) + "\n")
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


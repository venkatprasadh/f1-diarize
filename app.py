"""
F1 Race Commentary - Speaker Diarization Pipeline
==================================================
Combines OpenAI Whisper (transcription) + Pyannote (speaker diarization)
to produce a speaker-labeled transcript of your F1 highlights audio.

Requirements:
    pip install whisperx torch torchaudio pyannote.audio ffmpeg-python

You also need a FREE Hugging Face token with access to:
    - https://huggingface.co/pyannote/speaker-diarization-3.1
    - https://huggingface.co/pyannote/segmentation-3.0
    - https://huggingface.co/pyannote/speaker-diarization-community-1

Usage:
    python f1_diarize.py --audio your_f1_clip.mp4 --speakers 3

Outputs:
    - f1_transcript.txt   → Human-readable speaker-labeled transcript
    - f1_transcript.json  → Machine-readable structured output
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows to prevent UnicodeEncodeError with emojis/arrows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# ── Dependency check ─────────────────────────────────────────────────────────

def check_dependencies():
    missing = []
    try:
        import whisperx
    except ImportError:
        missing.append("whisperx")
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        missing.append("pyannote.audio")
    try:
        import torch
    except ImportError:
        missing.append("torch")
    if missing:
        print(f"[ERROR] Missing packages: {', '.join(missing)}")
        print("Install with:")
        print("  pip install whisperx pyannote.audio torch torchaudio")
        sys.exit(1)

# ── Audio preprocessing ───────────────────────────────────────────────────────

def preprocess_audio(input_path: str, output_path: str = "f1_mono_16k.wav") -> str:
    """
    Convert any audio/video to mono WAV at 16kHz.
    Whisper and Pyannote are both trained on this format.
    """
    print(f"[1/4] Preprocessing audio → {output_path}")
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",           # mono
        "-ar", "16000",       # 16kHz sample rate
        "-vn",                # strip video if input is .mp4
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] ffmpeg failed:\n{result.stderr}")
        sys.exit(1)
    print(f"         Done → {output_path}")
    return output_path

# ── Transcription with WhisperX ───────────────────────────────────────────────

def transcribe(audio_path: str, model_size: str = "medium", device: str = "cpu"):
    """
    Run WhisperX transcription with word-level timestamps.
    Word-level timestamps are essential for accurate speaker alignment.
    """
    import whisperx

    print(f"[2/4] Transcribing with WhisperX ({model_size}) on {device}...")
    compute_type = "float16" if device == "cuda" else "int8"

    model = whisperx.load_model(model_size, device, compute_type=compute_type)
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=16)

    # Align for word-level timestamps (required for tight diarization)
    align_model, metadata = whisperx.load_align_model(
        language_code=result["language"], device=device
    )
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, device,
        return_char_alignments=False
    )
    print(f"         Language detected: {result.get('language', 'en')}")
    print(f"         Segments: {len(result['segments'])}")
    return result

# ── Diarization with Pyannote ─────────────────────────────────────────────────

def diarize(audio_path: str, hf_token: str, num_speakers: int = None,
            min_speakers: int = None, max_speakers: int = None):
    """
    Run Pyannote speaker diarization.
    For F1 commentary, typical speakers: main commentator, co-commentator,
    pit lane reporter, driver radio.
    """
    from pyannote.audio import Pipeline
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3/4] Running Pyannote diarization on {device}...")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token
    )
    pipeline.to(torch.device(device))

    # Build kwargs — specify speaker count if known (improves accuracy)
    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers:
            kwargs["min_speakers"] = min_speakers
        if max_speakers:
            kwargs["max_speakers"] = max_speakers

    # Load audio manually using standard library wave + numpy to bypass torchaudio/torchcodec backend issues
    import wave
    import numpy as np

    with wave.open(audio_path, 'rb') as w:
        params = w.getparams()
        frames = w.readframes(params.nframes)
        
        if params.sampwidth == 2:
            dtype = np.int16
        elif params.sampwidth == 1:
            dtype = np.uint8
        elif params.sampwidth == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported sample width: {params.sampwidth}")
            
        waveform_np = np.frombuffer(frames, dtype=dtype)
        if dtype == np.int16:
            waveform_np = waveform_np.astype(np.float32) / 32768.0
        elif dtype == np.int32:
            waveform_np = waveform_np.astype(np.float32) / 2147483648.0
        elif dtype == np.uint8:
            waveform_np = (waveform_np.astype(np.float32) - 128.0) / 128.0
            
        waveform = torch.tensor(waveform_np).unsqueeze(0)
        sample_rate = params.framerate

    audio_input = {"waveform": waveform, "sample_rate": sample_rate}

    diarization_result = pipeline(audio_input, **kwargs)
    print("         Diarization complete.")
    return diarization_result

# ── Alignment: merge transcript + speaker labels ──────────────────────────────

def align_transcript_with_speakers(whisperx_result, diarization_result):
    """
    Assign each transcribed word to a speaker based on timestamp overlap.
    Strategy: for each word, find which speaker segment contains its midpoint.
    """
    import whisperx

    print("[4/4] Aligning speakers with transcript...")

    # Build a flat list of (start, end, speaker) from diarization
    speaker_segments = []
    annotation = getattr(diarization_result, "speaker_diarization", diarization_result)
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speaker_segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })

    def find_speaker(word_start, word_end):
        """Find speaker for a word by checking overlap."""
        word_mid = (word_start + word_end) / 2
        best_speaker = "UNKNOWN"
        best_overlap = 0
        for seg in speaker_segments:
            overlap = min(word_end, seg["end"]) - max(word_start, seg["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = seg["speaker"]
        return best_speaker

    # Attach speaker labels to each segment
    labeled_segments = []
    for segment in whisperx_result["segments"]:
        words = segment.get("words", [])
        if not words:
            # Fall back to segment-level timestamps if no words
            speaker = find_speaker(segment["start"], segment["end"])
            labeled_segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "speaker": speaker,
                "text": segment["text"].strip()
            })
            continue

        # Group consecutive words by speaker into sub-segments
        current_speaker = None
        current_words = []
        current_start = None

        for word in words:
            w_start = word.get("start", segment["start"])
            w_end = word.get("end", segment["end"])
            speaker = find_speaker(w_start, w_end)

            if speaker != current_speaker:
                if current_words:
                    labeled_segments.append({
                        "start": current_start,
                        "end": current_words[-1].get("end", w_end),
                        "speaker": current_speaker,
                        "text": " ".join(w["word"].strip() for w in current_words)
                    })
                current_speaker = speaker
                current_words = [word]
                current_start = w_start
            else:
                current_words.append(word)

        if current_words:
            labeled_segments.append({
                "start": current_start,
                "end": current_words[-1].get("end", segment["end"]),
                "speaker": current_speaker,
                "text": " ".join(w["word"].strip() for w in current_words)
            })

    return labeled_segments

# ── Output formatting ─────────────────────────────────────────────────────────

def format_time(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mm format."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"

def save_outputs(labeled_segments, txt_path="f1_transcript.txt",
                 json_path="f1_transcript.json"):
    """Save transcript in both human-readable and JSON formats."""

    # ── Assign friendly names for F1 context ─────────────────────────────────
    # Pyannote labels speakers as SPEAKER_00, SPEAKER_01, etc.
    # You can rename them here after reviewing the output.
    speaker_map = {}  # e.g., {"SPEAKER_00": "David Croft", "SPEAKER_01": "Karun Chandhok"}
    def label(speaker):
        return speaker_map.get(speaker, speaker)

    # ── Text output ───────────────────────────────────────────────────────────
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("F1 COMMENTARY — SPEAKER-LABELED TRANSCRIPT\n")
        f.write("=" * 60 + "\n\n")

        prev_speaker = None
        for seg in labeled_segments:
            spk = label(seg["speaker"])
            ts = f"[{format_time(seg['start'])} → {format_time(seg['end'])}]"

            # Print speaker header only when speaker changes
            if spk != prev_speaker:
                f.write(f"\n{'─'*50}\n")
                f.write(f"  {spk}\n")
                f.write(f"{'─'*50}\n")
                prev_speaker = spk

            f.write(f"  {ts}  {seg['text']}\n")

    print(f"\n✅ Saved text transcript → {txt_path}")

    # ── JSON output ───────────────────────────────────────────────────────────
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(labeled_segments, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved JSON output     → {json_path}")

    # ── Console preview ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TRANSCRIPT PREVIEW (first 20 segments)")
    print("="*60)
    for seg in labeled_segments[:20]:
        ts = f"{format_time(seg['start'])} → {format_time(seg['end'])}"
        print(f"  [{ts}]  {label(seg['speaker']):<15}  {seg['text']}")

# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="F1 Commentary Speaker Diarization (Whisper + Pyannote)"
    )
    parser.add_argument(
        "--audio", required=True,
        help="Path to your F1 audio/video file (mp3, mp4, wav, m4a, etc.)"
    )
    parser.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face token (or set HF_TOKEN env var)"
    )
    parser.add_argument(
        "--model", default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: medium). Use large-v3 for best accuracy."
    )
    parser.add_argument(
        "--speakers", type=int, default=None,
        help="Exact number of speakers if known (e.g. 3 for main + co + pit)"
    )
    parser.add_argument(
        "--min_speakers", type=int, default=2,
        help="Minimum expected speakers (default: 2)"
    )
    parser.add_argument(
        "--max_speakers", type=int, default=5,
        help="Maximum expected speakers (default: 5)"
    )
    parser.add_argument(
        "--out_txt", default="f1_transcript.txt",
        help="Output path for text transcript"
    )
    parser.add_argument(
        "--out_json", default="f1_transcript.json",
        help="Output path for JSON transcript"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    check_dependencies()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🏎  F1 Commentary Diarization Pipeline")
    print(f"   Audio   : {args.audio}")
    print(f"   Model   : whisperx/{args.model}")
    print(f"   Device  : {device}")
    if args.speakers:
        print(f"   Speakers: {args.speakers} (exact)")
    else:
        print(f"   Speakers: {args.min_speakers}–{args.max_speakers} (auto-detect)")
    print()

    if not args.hf_token:
        print("[ERROR] Hugging Face token required.")
        print("  Option 1: --hf_token hf_xxxx...")
        print("  Option 2: export HF_TOKEN=hf_xxxx...")
        print("\n  Get your free token at: https://huggingface.co/settings/tokens")
        print("  Then accept model access at:")
        print("    https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("    https://huggingface.co/pyannote/segmentation-3.0")
        print("    https://huggingface.co/pyannote/speaker-diarization-community-1")
        sys.exit(1)

    # Step 1 — Preprocess
    wav_path = preprocess_audio(args.audio)

    # Step 2 — Transcribe
    whisper_result = transcribe(wav_path, model_size=args.model, device=device)

    # Step 3 — Diarize
    diarization_result = diarize(
        wav_path,
        hf_token=args.hf_token,
        num_speakers=args.speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers
    )

    # Step 4 — Align & save
    labeled_segments = align_transcript_with_speakers(whisper_result, diarization_result)
    save_outputs(labeled_segments, txt_path=args.out_txt, json_path=args.out_json)

    print("\n🏁 Done! Tip: open f1_transcript.txt and rename SPEAKER_00/01/02")
    print("   to the actual commentator names in the speaker_map dict in save_outputs().")


if __name__ == "__main__":
    main()

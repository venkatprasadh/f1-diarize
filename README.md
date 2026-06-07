# 🏎️ F1 Diarize: F1 Commentary Speaker Diarization Pipeline

A high-performance pipeline that combines **OpenAI Whisper (via WhisperX)** and **Pyannote.audio** to transcribe and label speakers (diarize) in Formula 1 race commentary, highlights, or videos.

It processes any media file, transcribes the speech with precise word-level timestamps, detects individual speakers (e.g., lead commentator, co-commentator, team radio), aligns them, and outputs both a clean, human-readable transcript and a machine-readable JSON structure.

---

## 📊 Pipeline Overview

The pipeline executes in 4 stages:

```mermaid
graph TD
    A[Input Video/Audio highlights.mp4] -->|1. ffmpeg| B(Mono 16kHz WAV f1_mono_16k.wav)
    B -->|2. WhisperX| C(Transcription with word-level timestamps)
    B -->|3. Pyannote.audio| D(Speaker turns SPEAKER_00, SPEAKER_01)
    C & D -->|4. Alignment| E(Speaker-aligned transcript segments)
    E -->|Export| F[f1_transcript.txt Human-readable]
    E -->|Export| G[f1_transcript.json Structured JSON]
```

1. **Audio Preprocessing (`ffmpeg`)**: Standardizes input audio/video into mono, 16kHz WAV format (the target format for both Whisper and Pyannote models).
2. **Transcription (`WhisperX`)**: Transcribes the audio and generates word-level timestamps via forced alignment.
3. **Diarization (`Pyannote.audio`)**: Analyzes the voice prints to detect speaker segments and cluster them.
4. **Alignment & Post-Processing**: Assigns each transcribed word to its speaker based on overlapping timestamps, resolving speaker transitions at sub-second boundaries.

---

## 🛠️ Prerequisites & Setup

### 1. System Dependencies
You must have `ffmpeg` installed and available on your system path.
- **Windows**: Install via [Scoop](https://scoop.sh/) (`scoop install ffmpeg`), [Chocolatey](https://chocolatey.org/) (`choco install ffmpeg`), or download binaries directly.
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt install ffmpeg`

### 2. Python Packages
Install the required packages. A CUDA-capable GPU is highly recommended for faster transcription and diarization.

```bash
pip install whisperx pyannote.audio torch torchaudio ffmpeg-python
```

### 3. Hugging Face Access (Required)
Pyannote.audio models are hosted on Hugging Face. You must:
1. Create a free Hugging Face account at [huggingface.co](https://huggingface.co/).
2. Accept the user agreements for the following three models:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
3. Generate an **Access Token** (Read permission) under [Hugging Face Settings -> Tokens](https://huggingface.co/settings/tokens).

---

## 🚀 Usage

### Environment Variable Setup (Recommended)
You can expose your Hugging Face token to the script by setting an environment variable:
```powershell
# Windows PowerShell
$env:HF_TOKEN="your_hf_token_here"

# Windows Command Prompt
set HF_TOKEN=your_hf_token_here

# macOS/Linux Bash
export HF_TOKEN="your_hf_token_here"
```

### Run Commands

#### A. Basic Usage (Auto-detect Speakers)
Let the pipeline automatically detect how many speakers are in the audio:
```bash
python app.py --audio highlights.mp4
```
*(If the environment variable is not set, pass the token directly)*:
```bash
python app.py --audio highlights.mp4 --hf_token your_hf_token_here
```

#### B. Specifying Speaker Count (Improves Accuracy)
If you know the exact number of commentators/speakers (e.g. 3 for Lead Commentator + Co-Commentator + Pit Lane Reporter):
```bash
python app.py --audio highlights.mp4 --speakers 3
```

#### C. High-Accuracy Mode (Requires GPU)
Use a larger Whisper model (e.g. `large-v3`) to improve transcription quality:
```bash
python app.py --audio highlights.mp4 --model large-v3
```

---

## ⚙️ Command Line Interface

| Option | Default | Description |
| :--- | :--- | :--- |
| `--audio` | *Required* | Path to the input audio/video file (`.mp3`, `.mp4`, `.wav`, etc.) |
| `--hf_token` | `""` | Hugging Face API token (defaults to `HF_TOKEN` environment variable) |
| `--model` | `medium` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3` |
| `--speakers` | `None` | Exact number of speakers (overrides min/max below if set) |
| `--min_speakers`| `2` | Minimum number of expected speakers |
| `--max_speakers`| `5` | Maximum number of expected speakers |
| `--out_txt` | `f1_transcript.txt` | Output path for the human-readable text transcript |
| `--out_json` | `f1_transcript.json` | Output path for the structured JSON data |

---

## 📝 Customizing Speaker Names

By default, Pyannote labels speakers as `SPEAKER_00`, `SPEAKER_01`, etc. You can easily map these to actual commentator names:

1. Run the pipeline and inspect the output in [f1_transcript.txt](file:///d:/GitHubClones/f1-diarize/f1_transcript.txt).
2. Note which voices correspond to which speaker IDs.
3. Open [app.py](file:///d:/GitHubClones/f1-diarize/app.py) and modify `speaker_map` inside the `save_outputs` function:
   ```python
   # Inside app.py -> save_outputs()
   speaker_map = {
       "SPEAKER_00": "Alex Jacques",
       "SPEAKER_01": "Jolyon Palmer",
       "SPEAKER_02": "Lewis Hamilton (Radio)"
   }
   ```

---

## 📄 Example Outputs

### Human-Readable Format (`f1_transcript.txt`)
```text
F1 COMMENTARY — SPEAKER-LABELED TRANSCRIPT
============================================================

──────────────────────────────────────────────────
   Jolyon Palmer
──────────────────────────────────────────────────
  [00:00:00.49 → 00:00:05.63]  There is drizzle in the air, and I'm hearing that there is a big difference in starting tire.
  [00:00:05.77 → 00:00:09.98]  And it looks like the McLarens are opting for intermediate tires to start the race.

──────────────────────────────────────────────────
  Alex Jacques
──────────────────────────────────────────────────
  [00:00:12.16 → 00:00:14.48]  Round five begins in a few moments' time.
  [00:00:18.56 → 00:00:21.66]  And the lights have not gone out, and there must be yellow lights.
  [00:00:21.78 → 00:00:23.59]  An extra formation lap has been called.
```

### Structured Format (`f1_transcript.json`)
```json
[
  {
    "start": 0.49,
    "end": 5.63,
    "speaker": "SPEAKER_01",
    "text": "There is drizzle in the air, and I'm hearing that there is a big difference in starting tire."
  },
  {
    "start": 5.77,
    "end": 9.98,
    "speaker": "SPEAKER_01",
    "text": "And it looks like the McLarens are opting for intermediate tires to start the race."
  }
]
```

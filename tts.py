"""
Qwen3-TTS worker for curate_clip.py (Apache 2.0, English and Chinese). Runs in its own environment, so its packages
never touch the main one. One-time setup (the model downloads itself on the first run):

    conda create -y -n qwentts python=3.12
    ~/anaconda3/envs/qwentts/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    ~/anaconda3/envs/qwentts/bin/pip install -U qwen-tts soundfile

Usage: tts.py VOICE LANGUAGE STYLE, with a JSON list on stdin: [{"text": ..., "out": "x.wav", "max_s": 5.2}, ...]
STYLE says in plain words how to speak. A line longer than max_s gets new takes, then is sped up slightly (MAX_TEMPO).
Prints [{"out": ..., "seconds": ...}] as the last line.

    echo '[{"text": "No way!", "out": "hi.wav", "max_s": 5}]' | ~/anaconda3/envs/qwentts/bin/python tts.py Ryan English "excited"

Uses the GPU if MIN_FREE_GB is free, otherwise the CPU (slower, same voice).
"""
import json
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MIN_FREE_GB = 5.5
MAX_TEMPO = 1.15
TAKES = 3


def trim(audio, sr):
    """Cut the silence at both ends."""
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    return audio[max(0, loud[0] - sr // 50):loud[-1] + sr // 10] if len(loud) else audio


def main():
    voice, language, style = sys.argv[1:4]
    jobs, done = json.load(sys.stdin), []
    gpu = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 1e9 >= MIN_FREE_GB
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0" if gpu else "cpu",
                                          dtype=torch.bfloat16 if gpu else torch.float32, attn_implementation="sdpa")
    print(f"Qwen3-TTS on {'GPU' if gpu else 'CPU'}", file=sys.stderr)
    for job in jobs:
        best = None
        for seed in range(TAKES):
            torch.manual_seed(seed)   # same text, voice and style -> same audio
            wavs, sr = model.generate_custom_voice(text=job["text"], language=language, speaker=voice, instruct=style,
                                                   max_new_tokens=160)   # about 13 s: stops a runaway take
            audio = trim(np.asarray(wavs[0], dtype=np.float32), sr)
            if best is None or len(audio) < len(best):
                best = audio
            if len(best) / sr <= job["max_s"]:
                break
        sf.write(job["out"], best, sr)
        seconds = len(best) / sr
        if seconds > job["max_s"]:
            tempo = min(MAX_TEMPO, seconds / job["max_s"] * 1.01)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                            "-af", f"atempo={tempo:.3f}", job["out"]], input=best.tobytes(), check=True)
            seconds /= tempo
        done.append({"out": job["out"], "seconds": seconds})
    print(json.dumps(done))


if __name__ == "__main__":
    main()

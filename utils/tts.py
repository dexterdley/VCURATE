"""
Voice-over for the highlight videos. This file has two parts:
  - add_voice(): imported by curate_clip_api.py; mixes the narration into the finished video
  - main():      the Qwen3-TTS worker (Apache 2.0, English and Chinese), which add_voice() starts in its own environment,
                 so its packages never touch the main one

One-time setup (the model downloads itself on the first run):

    conda create -y -n qwentts python=3.12
    ~/anaconda3/envs/qwentts/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    ~/anaconda3/envs/qwentts/bin/pip install -U qwen-tts soundfile

Worker usage: utils/tts.py VOICE LANGUAGE STYLE, with a JSON list on stdin: [{"text": ..., "out": "x.wav", "max_s": 5.2}, ...]
STYLE says in plain words how to speak. A line longer than max_s gets new takes, then is sped up slightly (MAX_TEMPO).
Prints [{"out": ..., "seconds": ...}] as the last line.

    echo '[{"text": "No way!", "out": "hi.wav", "max_s": 5}]' | ~/anaconda3/envs/qwentts/bin/python utils/tts.py Ryan English "excited"

Uses the GPU if MIN_FREE_GB is free, otherwise the CPU (slower, same voice).
"""
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import textwrap

TTS_PYTHON = os.environ.get("TTS_PYTHON", sys.executable)
# TTS_PYTHON = os.environ.get("TTS_PYTHON", os.path.expanduser("~/anaconda3/envs/qwentts/bin/python"))

VOICES = {"Ryan": "English", "Aiden": "English", "Vivian": "English", "Serena": "Chinese", "Uncle_Fu": "Chinese",
          "Dylan": "Chinese", "Eric": "Chinese"}   # the voice also sets the script language; Dylan: Beijing, Eric: Sichuan accent
VOICE_DELAY = 0.3   # seconds from the start of a clip to its narration

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MIN_FREE_GB = 5.5
MAX_TEMPO = 1.15
TAKES = 3

def subtitles(jobs, starts, seconds, width):
    """ffmpeg filters that show each line a few words at a time, timed by the length of the text."""
    from combine_highlights import FONT, esc   # here, because the qwentts environment can't import it
    parts = []
    for job, t, sec in zip(jobs, starts, seconds):
        chunks = textwrap.wrap(job["text"].translate(str.maketrans("‘’“”", "''\"\"")), width)
        for chunk in chunks:
            end = t + sec * len(chunk) / sum(map(len, chunks))
            text = chunk.replace("\\", "").replace(":", "\\:").replace("'", "'\\\\\\''")
            parts.append(f"drawtext=fontfile='{esc(FONT)}':text='{text}':expansion=none:fontsize='min(w,h)/13':"
                         f"fontcolor=yellow:borderw=6:bordercolor=black:x=(w-text_w)/2:y=h*0.72:"
                         f"enable='gte(t,{t:.2f})*lt(t,{end:.2f})'")
            t = end
    return ",".join(parts)

def add_voice(args, lines):
    """Speak {clip index: text} over the finished video; its own sound gets quieter under the voice."""
    video = os.path.join(args.out_dir, args.out_name)
    tmp_video = video.replace(".mp4", "_voice.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [{"text": lines[i], "out": f"{tmp}/{i}.wav", "max_s": args.window - 0.5} for i in sorted(lines)]
        
        r = subprocess.run([TTS_PYTHON, os.path.abspath(__file__), args.tts_voice, VOICES[args.tts_voice], args.tts_style],
                           input=json.dumps(jobs), text=True, check=True, stdout=subprocess.PIPE)
        seconds = [x["seconds"] for x in json.loads(r.stdout.strip().splitlines()[-1])]
        starts = [i * args.window + VOICE_DELAY for i in sorted(lines)]
        subs = subtitles(jobs, starts, seconds, 18 if VOICES[args.tts_voice] == "English" else 10)

        graph = "".join(f"[{n}:a]adelay={int((i * args.window + VOICE_DELAY) * 1000)}:all=1[a{n}];"
                        for n, i in enumerate(sorted(lines), 1))
        graph += "".join(f"[a{n}]" for n in range(1, len(jobs) + 1))
        graph += (f"amix=inputs={len(jobs)}:normalize=0, volume=2, apad, asplit[voice][key];"
                  "[0:a][key]sidechaincompress=threshold=0.02:ratio=8:release=400[game];"
                  "[game][voice]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]")
        
        graph += f";[0:v]{subs}[v]"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, *[a for j in jobs for a in ("-i", j["out"])],
                        "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", tmp_video], check=True)
        
    os.replace(tmp_video, video)


def trim(audio, sr):
    """Cut the silence at both ends."""
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    return audio[max(0, loud[0] - sr // 50):loud[-1] + sr // 10] if len(loud) else audio


def main():
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    """The worker: runs in the qwentts environment, so its packages are imported here and not at the top."""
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

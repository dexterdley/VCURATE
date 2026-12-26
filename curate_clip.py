"""
Find the best scenes in one gameplay video with a VLM and join them into a highlight video.

  1. Sample: one 2x2 grid of 4 frames per window (--window s long, one every --stride s), chunk by chunk
  2. Tag:    the VLM puts each window in one category (driving, gunfight, aerial, ...) and rates
             its excitement 1-5.
  3. Merge:  consecutive windows with the same category form a segment
  4. Pick:   each category's most exciting segment first, then the 2nd, 3rd ... best, until the clips
             fill --duration seconds (--duration 0: one clip per category)
  5. Render: cut the clips (clips/01_driving.mp4 ...) and join them in category order with ffmpeg

--prompt adds what you want to see (e.g. "car chases and explosions") to the VLM question, so the
excitement rating also reflects it.
--crop True makes a 9:16 phone video (1080x1920): the full picture in the middle over a blurred background.

Big videos: --chunk_min splits a video into chunks and --chunks chooses which ones to tag
("all", "0-4", "0,3,10-12"). A folder of pre-split parts (e.g. gta6/parts/gta6_000.mp4 ...) also works:
each file is one chunk. Only one chunk's grids are in memory at a time.

Usage:
  python curate_clip.py --input_video /mnt/e/VSLICE_youtube/gaming/edci7xFRVh0.mp4 --input_title "WhereWindsMeet" --out_dir ./outputs/gaming --duration 90 
  --prompt "Focus on the exciting sword fight battle " 
  --hook "The boss fight is CRAZY!" --model_path="../VSLICE/MiniCPM-V-2_6-int4"

Optional styling (all off by default; without these flags the output is unchanged):
  --hook auto          the VLM picks the opening clip and writes a short hook, shown on it (or --hook "your text")
  --tts True           the VLM writes narration, Qwen3-TTS speaks it (utils/tts.py has the one-time setup);
                       --tts_voice and --tts_style ("calm, dry humour") change the delivery
  --bgm Voltaic        looped music: a name from music/ or any audio file; it gets quieter under the voice
  --reuse_plan True    skip tagging and render the clips in <out_dir>/plan.json again, e.g. to try another voice.
                       Saved hook / narration text is reused too, so you can edit it in plan.json first.

plan.json records the picks, and the hook and narration if used.
"""
import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
import tqdm 

import cv2
from PIL import Image, ImageDraw, ImageFont

from combine_highlights import FONT, esc, local_path, music_tracks, probe
from utils.tts import add_voice, VOICES
from utils.models import load_vlm, minicpm_extract_title_and_keywords, minicpm_inference
from utils.prompts import PROMPT, PROMPT_IMPT, FOCUS, HOOK_PROMPT, SCRIPT_PROMPT, BOX_PROMPT, VOICE_PROMPT

CATEGORIES = ["action", "exploration", "skill", "funny", "cute", "emotional", "talking", "scenery", "other"]

# TTS_PYTHON = os.environ.get("TTS_PYTHON", os.path.expanduser("~/anaconda3/envs/qwentts/bin/python"))
TTS_PYTHON = os.environ.get("TTS_PYTHON", sys.executable)   # see utils/tts.py
VOICES = {"Ryan": "English", "Aiden": "English", "Vivian": "English", "Serena": "Chinese", "Uncle_Fu": "Chinese",
          "Dylan": "Chinese", "Eric": "Chinese"}   # the voice also sets the script language; Dylan: Beijing, Eric: Sichuan accent

HOOK_S = 2.5        # seconds the hook text stays on screen
VOICE_DELAY = 0.3   # seconds from the start of a clip to its narration
VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi")

def save_plan():
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

# ───────────────────────── Video Editing Functions ─────────────────────────

def make_chunks(src, chunk_min):
    """[(path, start, end)]: each video in a folder is one chunk; a single video is cut every chunk_min minutes."""
    if os.path.isdir(src):
        files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT))
        return [(f, 0.0, probe(f)[0]) for f in files]
    dur, step = probe(src)[0], chunk_min * 60
    return [(src, k * step, min((k + 1) * step, dur)) for k in range(math.ceil(dur / step))]

def window_starts(c0, c1, win):
    """Back-to-back windows: each one starts where the last one ends."""
    return [round(c0 + i * win, 3) for i in range(int((c1 - c0) // win))]

def window_frames(cap, t0, win, size):
    """4 frames spread evenly over [t0, t0 + win): one seek, then sequential grabs."""
    times = [t0 + win * (i + 0.5) / 4 for i in range(4)]
    cap.set(cv2.CAP_PROP_POS_MSEC, times[0] * 1000)
    frames = []
    for t in times:
        while cap.get(cv2.CAP_PROP_POS_MSEC) < t * 1000 - 20:
            if not cap.grab():
                return None
        ok, f = cap.read()
        if not ok:
            return None
        frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_BGR2RGB)))
    return frames

def make_grid(frames, gap=4):
    """Tile 4 equally sized frames into a 2x2 grid with small 1-4 labels (as in api/annotate_reasons.py)."""
    w, h = frames[0].size
    grid = Image.new("RGB", (2 * w + gap, 2 * h + gap), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.load_default(size=max(14, h // 16))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for i, im in enumerate(frames[:4]):
        x, y = (i % 2) * (w + gap), (i // 2) * (h + gap)
        grid.paste(im, (x, y))
        draw.rectangle([x, y, x + 22, y + 22], fill=(0, 0, 0))
        draw.text((x + 6, y + 2), str(i + 1), fill=(255, 255, 255), font=font)
    return grid

def to_jpeg(img, quality=90):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

def cut_clip(args, picks, hook):
    inputs = [a for p in picks for a in ("-ss", str(p["t"]), "-t", str(args.window), "-i", p["file"])]
    graph = streams = ""
    for i, p in enumerate(picks):
        v = f"[{i}:v]"
        if args.crop:
            if p["cx"] is not None:   # crop around the subject; ffmpeg keeps it inside the frame
                graph += f"{v}crop=ih*9/16:ih:iw*{p['cx']:.3f}-ow/2:0,scale=1080:1920,setsar=1[v{i}];"
            else:                     # full picture over a blurred copy
                graph += (f"{v}split[x{i}][y{i}];"
                          f"[x{i}]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg{i}];"
                          f"[y{i}]scale=1080:1920:force_original_aspect_ratio=decrease[fg{i}];"
                          f"[bg{i}][fg{i}]overlay=(W-w)/2:(H-h)/2,setsar=1[v{i}];")
            v = f"[v{i}]"
        streams += f"{v}[{i}:a]"
    graph += f"{streams}concat=n={len(picks)}:v=1:a=1[v][a]"
    vout = "[v]"

    if hook:
        hook = hook.translate(str.maketrans("‘’“”", "''\"\""))
        for i, line in enumerate(textwrap.wrap(hook, 20)):   # one drawtext per line keeps every line centred
            text = line.replace("\\", "").replace(":", "\\:").replace("'", "'\\\\\\''")
            graph += (f";{vout}drawtext=fontfile='{esc(FONT)}':text='{text}':expansion=none:"
                      f"fontsize='min(w,h)/14':fontcolor=white:borderw=5:bordercolor=black:"
                      f"x=(w-text_w)/2:y='h*0.14+{i}*min(w,h)/11':enable='lt(t,{HOOK_S})'[hook{i}]")
            vout = f"[hook{i}]"

    out = os.path.join(args.out_dir, args.out_name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph,
                    "-map", vout, "-map", "[a]",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", out], check=True)
    print(f"Saved {len(picks)} clips to {out}")


# ───────────────────────── API Functions ─────────────────────────

def parse_json(text):
    """(overview, category, excitement) from the model's JSON answer"""
    m = re.search(r"\{.*?\}", text or "", re.S)
    try:
        d = json.loads(m[0]) if m else {}
        overview, cat, exc = str(d.get("overview", "")).strip().lower(), str(d.get("category", "")).strip().lower(), int(d.get("excitement", 0))
    except (ValueError, ValueError, TypeError):
        return None
    return (overview, cat, min(5, max(1, exc)))

def parse_impt_json(text):
    m = re.search(r"\{.*?\}", text or "", re.S)
    try:
        d = json.loads(m[0])
        score = min(1.0, max(0.0, float(d["importance"])))
        return str(d.get("overview", "")).strip().lower(), str(d.get("category", "")).strip().lower(), score
    except (ValueError, TypeError, KeyError):
        return None

def ask(model, processor, prompt, img=None, max_new_tokens=128):
    content = [img, prompt] if img is not None else [prompt]
    return model.chat(image=None, msgs=[{"role": "user", "content": content}],
                      tokenizer=processor.tokenizer, processor=processor,
                      sampling=False, num_beams=1, repetition_penalty=1.0,
                      max_new_tokens=max_new_tokens)

def subject_cx(api, model, args, p):
    """Subject centre as a fraction of the width (0-1), or None -> blurred background"""
    cap = cv2.VideoCapture(p["file"])
    cap.set(cv2.CAP_PROP_POS_MSEC, (p["t"] + args.window / 2) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None
    s = 1280 / max(f.shape[:2])
    w, h = int(f.shape[1] * s), int(f.shape[0] * s)
    img = Image.fromarray(cv2.cvtColor(cv2.resize(f, (w, h)), cv2.COLOR_BGR2RGB))
    resp = ask(api, model, BOX_PROMPT.format(w=w, h=h), args.concurrency, to_jpeg(img))
    print(f"box @ {p['t']}s: {resp}")
    try:
        x1, _, x2, _ = json.loads(re.search(r"\{.*\}", resp, re.S)[0])["box"]
        crop_w = h * 9 / 16
        if w <= crop_w or x2 - x1 > 1.5 * crop_w:   # already vertical, or subject too wide
            return None
        return (x1 + x2) / 2 / w
    except (TypeError, ValueError, KeyError):
        return None

def process_video(args, model, processor):

    chunks = make_chunks(args.input_video, args.chunk_min)
    prompt = PROMPT_IMPT.format(win=args.window, title=args.input_title, cats=", ".join(CATEGORIES),
                           focus=FOCUS.format(prompt=args.prompt) if args.prompt else "")

    memory = []

    for k in range(len(chunks)):
        path, start, end = chunks[k]
        cap = cv2.VideoCapture(path)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        scale = args.max_side / max(w, h)
        size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        times, grids = [], []   # one chunk at a time keeps memory small

        for t in window_starts(start, end, args.window):
            frames = window_frames(cap, t, args.window, size)
            if frames is None:
               continue
            times.append(t)
            grids.append(make_grid(frames))
        cap.release()
        print(f"[{args.input_title}] Chunk {k}: Inferring the local model about {len(grids)} windows")

        responses = []
        for img in tqdm.tqdm(grids):
            y_out = ask(model, processor, prompt, img) # model response
            responses.append(y_out)

        for t, response in zip(times, responses):
            tag = parse_impt_json(response)
            # print(tag)
            memory.append({"file": path, "t": t, "overview": tag[0], "category": tag[1], "importance": tag[2]})

    sorted_memory = sorted((x for x in memory if x["importance"] >= 0.75), key=lambda x: x["importance"], reverse=True)
    top_k = int(args.duration/args.window)
    picks = sorted_memory[:top_k]
    # picks = sorted((x for x in picks), key=lambda x: x["t"]) # sort chronologically

    if not picks:
        print("No clips to join, skipping. Check")
        return

    video_moments = "\n".join(f"{i}. {p['overview']}" for i, p in enumerate(picks, 1))

    hook = args.hook
    if hook == "auto":
        hook_prompt = HOOK_PROMPT.format(title=args.input_title, video_moments=video_moments)
        hook = ask(model, processor, hook_prompt).strip('"')
    print(f"Using Hook: {hook}")

    #if args.crop:
    #    for p in picks:
    #        p["cx"] = await subject_cx(api, config.model, args, p)

    with open(os.path.join(args.out_dir, Path(args.out_name).stem + ".json"), "w", encoding="utf-8") as f:
        json.dump({"hook": hook, "window": args.window, "picks": picks}, f, ensure_ascii=False, indent=2)

    cut_clip(args, picks, hook)


    if args.tts:
        voice_prompt = VOICE_PROMPT.format(title=args.input_title, video_moments=video_moments,
                                      lang=VOICES[args.tts_voice], words=int(args.window * 1.8))

        voice_response = ask(model, processor, voice_prompt, max_new_tokens=1024)
        found = re.findall(r'"clip"\s*:\s*"?(\d+)"?\s*,\s*"text"\s*:\s*"(.*?)"\s*\}', voice_response, re.S)
        lines = {int(c) - 1: text.replace('\\"', '"') for c, text in found if 1 <= int(c) <= len(picks)}

        if lines:
            print(f"Narration: {lines}")
            add_voice(args, lines)

    return None


def build_parser():
    p = argparse.ArgumentParser(description="Find the best scenes in one video with a VLM and join them into a highlight video")
    p.add_argument("--model_path", type=str, default="openbmb/MiniCPM-V-2_6-int4", help="Hugging Face repo ID")
    p.add_argument("--model_type", type=str, default="minicpm", choices=["minicpm"])
    p.add_argument("--input_video", required=True, help="Input source video")
    p.add_argument("--input_title", default="Ananta")
    p.add_argument("--out_dir", required=True, help="Output final video goes here")
    p.add_argument("--out_name", default="highlights.mp4")
    p.add_argument("--chunk_min", type=float, default=20, help="Chunk length in minutes for a single video")
    p.add_argument("--chunks", default="all", help="Chunks of video to tag: all | 0-4 | 0,3,10-12")
    p.add_argument("--window", type=float, default=8, help="Seconds per tagged window (4 frames)")
    p.add_argument("--prompt", default="", help='Optional: what you want to see, e.g. "car chases and explosions"')
    p.add_argument("--duration", type=int, default=90, help="Output length in seconds; 0 = one clip per category")
    p.add_argument("--clip_len", type=float, default=6, help="Seconds per clip; with --duration, the target used to choose the number of clips")
    p.add_argument("--crop", type=lambda x: x.lower() == "true", default=False, help="9:16 aspect ratio (1080x1920) with a blurred background")
    p.add_argument("--hook", default="auto", help='Opening text: "auto" = the VLM picks the opening clip and writes it, or your own text')
    p.add_argument("--tts", type=lambda x: x.lower() == "true", default=False, help="Spoken narration written by the VLM (setup: utils/tts.py)")
    p.add_argument("--tts_voice", default="Ryan", choices=VOICES, help="Ryan, Aiden: English; the others speak Chinese and get a Chinese script")
    p.add_argument("--tts_style", default="Excited young gaming streamer reacting live to a wild moment, fast, natural and playful, not like an announcer",
                   help="How to speak, in plain words")
    p.add_argument("--bgm", default="", help='Background music: a track name from music/ (e.g. Voltaic) or an audio file')
    p.add_argument("--bgm_vol", type=float, default=1.0, help="Background music volume (1 = just below the game sound)")
    p.add_argument("--reuse_plan", type=lambda x: x.lower() == "true", default=False, help="Skip tagging; render the clips in <out_dir>/plan.json again")
    p.add_argument("--max_side", type=int, default=512, help="Longer side of each frame in the grid")
    p.add_argument("--model", default=None, help="VLM model name (default: LLMConfig default)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    return p

def main():
    args = build_parser().parse_args()
    args.out_dir = local_path(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    src = args.input_video
    is_dir = os.path.isdir(args.input_video)
    videos = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT)) if is_dir else [src]

    # Load local model
    vlm_vars = load_vlm(args.model_path, args.model_type, device="cuda", load_in_4bit=True)
    model, tokenizer, processor, yes_id, no_id = vlm_vars

    for i, video in enumerate(videos, 1):
        args.input_video = video
        args.out_name = f"{Path(video).stem}_highlights.mp4"

        print(f"=== {i}/{len(videos)}: {video}")
        t = time.time()
        process_video(args, model, processor)
        print(f"Elapsed: {time.time() - t:.1f}s")

if __name__ == "__main__":
    main()
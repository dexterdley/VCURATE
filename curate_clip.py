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
  python curate_clip.py --input_video "/mnt/e/VSLICE_youtube/naraka/sr9Gv_ZQ0rM.mp4" --input_title "Ananta" --out_dir ./outputs --duration 90 --prompt "high-speed action" --crop True

Optional styling (all off by default; without these flags the output is unchanged):
  --hook auto          the VLM picks the opening clip and writes a short hook, shown on it (or --hook "your text")
  --tts True           the VLM writes narration, Qwen3-TTS speaks it (tts.py has the one-time setup);
                       --tts_voice and --tts_style ("calm, dry humour") change the delivery
  --bgm Voltaic        looped music: a name from music/ or any audio file; it gets quieter under the voice
  --reuse_plan True    skip tagging and render the clips in <out_dir>/plan.json again, e.g. to try another voice.
                       Saved hook / narration text is reused too, so you can edit it in plan.json first.

plan.json records the picks, and the hook and narration if used.
"""
import argparse
import asyncio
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

import cv2
from PIL import Image, ImageDraw, ImageFont

from api.vlm_api import VLMAPI, LLMConfig  # noqa: E402
from combine_highlights import FONT, esc, local_path, music_tracks, probe  # noqa: E402

# CATEGORIES = ["driving", "gunfight", "aerial", "melee", "cutscene", "exploration", "talented", "action", "skill", "funny", "cute", "emotional", "talking", "scenery", "menu", "other"]
CATEGORIES = ["action", "skill", "funny", "cute", "emotional", "talking", "scenery", "other"]
SKIP = {"cutscene", "menu", "other"}

CAPTIONS = {"driving": "Driving 飙车场景", "gunfight": "Gunfights 激烈枪战", "aerial": "Aerial 航拍视角",
            "melee": "Melee 近身格斗", "cutscene": "Cutscenes 过场动画", "exploration": "Exploration 自由探索"}
PROMPT = (
    'The 4 frames (left to right, top to bottom) are a {win:g}-second moment from a video about "{title}".\n'
    "First, give a one-sentence overview of what happens, then classify the moment into exactly one category: {cats}.\n"
    "action = fast or intense movement, fights, chases or crashes; skill = an impressive performance, trick, goal or play; "
    "funny = a joke, fail or silly behaviour; cute = adorable people or animals; "
    "emotional = strong feelings such as joy, tears, anger or tension; talking = a speech, interview or conversation; "
    "scenery = places, landscapes or calm views; other = titles, menus, adverts, black screens or anything else.\n"
    "{focus}Then rate how much the moment would make someone stop scrolling and watch, from 1 (skip it) to 5 (must see). "
    "Judge it against other videos of this kind, and use the full range.\n"
    'Answer with JSON only, like {{"overview": "A puppy slides across the ice", "category": "funny", "excitement": 4}}'
)
FOCUS = 'The viewer especially wants to see: "{prompt}". Rate higher the better the moment matches that.\n'

HOOK_PROMPT = (
    'A short TikTok highlight video of the game "{title}" shows these moments, in order:\n{video_moments}\n'
    "Write one on-screen hook for its first seconds that makes people keep watching: English, at most 8 words. "
    "Respond with a highly generic and catchy hook text only. No emojis or hashtags."
)

TTS_PYTHON = os.environ.get("TTS_PYTHON", os.path.expanduser("~/anaconda3/envs/qwentts/bin/python"))   # see tts.py
VOICES = {"Ryan": "English", "Aiden": "English", "Vivian": "English", "Serena": "Chinese", "Uncle_Fu": "Chinese",
          "Dylan": "Chinese", "Eric": "Chinese"}   # the voice also sets the script language; Dylan: Beijing, Eric: Sichuan accent
HOOK_S = 2.5        # seconds the hook text stays on screen
VOICE_DELAY = 0.3   # seconds from the start of a clip to its narration
SCRIPT_PROMPT = (
    'These are the clips of a short TikTok highlight video of the game "{title}". Each row is one clip: its number, then '
    "4 frames in time order. Each clip lasts about {sec:.0f} seconds. The categories are: {cats}.\n"
    "{focus}"
    "1. opener: the number of the clip with the most striking action, to open the video.\n"
    "2. hook: text for the opener that makes people keep watching, in {lang}, at most {hook_len}.\n"
    "3. lines: spoken commentary in {lang} for about half of the other clips (the rest keep only the game sound). Each "
    "line is at most {line_len}. Write what a friend would blurt out while watching, not a description of the picture: "
    "contractions, short bursts, real reactions, and a different opening each time. Stay true to the frames; do not "
    "invent names, features or results.\n"
    "No emojis or hashtags. Answer with JSON only, like "
    '{{"opener": 3, "hook": "...", "lines": [{{"clip": 1, "text": "..."}}]}}'
)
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
    streams = "".join(f"[{i}:v][{i}:a]" for i in range(len(picks)))
    graph, vout = f"{streams}concat=n={len(picks)}:v=1:a=1[v][a]", "[v]"
    if args.crop:   # full picture over a blurred copy that fills 1080x1920
        graph += (";[v]split[x][y];"
                  "[x]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
                  "[y]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
                  "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v916]")
        vout = "[v916]"

    if hook:
        hook = hook.translate(str.maketrans("‘’“”", "''\"\""))
        for i, line in enumerate(textwrap.wrap(hook, 20)):   # one drawtext per line keeps every line centred
            txt = os.path.join(args.out_dir, f"hook_{i}.txt")
            Path(txt).write_text(line, encoding="utf-8")
            graph += (f";{vout}drawtext=fontfile='{esc(FONT)}':textfile='{esc(txt)}':expansion=none:"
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

async def ask(api, model, prompt, concurrency, jpeg):
    async with asyncio.Semaphore(concurrency):
        resp = await api.infer_vqa(prompt=prompt, image=jpeg, media_type="image/jpeg", model_name=model)
    if resp and not resp.startswith("❌"):
        return resp
    await asyncio.sleep(1)
    return None

async def main_async(args):
    os.makedirs(args.out_dir, exist_ok=True)
    config = LLMConfig(timeout=args.timeout)
    if os.environ.get("YOUR_API_KEY"):
        config.api_key = os.environ["YOUR_API_KEY"]

    api = VLMAPI(config)    
    chunks = make_chunks(args.input_video, args.chunk_min)
    prompt = PROMPT.format(win=args.window, title=args.input_title, cats=", ".join(CATEGORIES),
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
            times.append(t)
            grid_img = to_jpeg(make_grid(frames))
            grids.append(grid_img)
        cap.release()

        print(f"[{args.input_title}] chunk {k}: prompting the API about {len(grids)} windows")
        responses = await asyncio.gather(*[ask(api, config.model, prompt, args.concurrency, g) for g in grids])
        
        for t, response in zip(times, responses):
            tag = parse_json(response)
            memory.append({"file": path, "t": t, "overview": tag[0], "category": tag[1], "excitement": tag[2]})

    sorted_memory = sorted((x for x in memory if x["excitement"] >= 4), key=lambda x: x["excitement"], reverse=True)
    top_k = int(args.duration/args.window)
    picks = sorted_memory[:top_k]
    # picks = sorted((x for x in picks), key=lambda x: x["t"]) # sort chronologically

    if not picks:
        print("No clips to join, skipping")
        await api.close()
        return

    video_moments = "\n".join(f"{i}. {p['overview']}" for i, p in enumerate(picks, 1))
    if args.hook != "auto":
        hook = args.hook
    else:
        hook = await api.get_response(HOOK_PROMPT.format(title=args.input_title, video_moments=video_moments), model_name=config.model)
    print(f"Hook: {hook}")

    cut_clip(args, picks, hook)

    await api.close()
    return None


def build_parser():
    p = argparse.ArgumentParser(description="Find the best scenes in one video with a VLM and join them into a highlight video")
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
    p.add_argument("--tts", type=lambda x: x.lower() == "true", default=False, help="Spoken narration written by the VLM (setup: tts.py)")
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
    
    src = args.input_video
    is_dir = os.path.isdir(args.input_video)
    videos = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT)) if is_dir else [src]

    for i, video in enumerate(videos, 1):
        args.input_video = video
        args.out_name = f"{Path(video).stem}_highlights.mp4"
        
        #if os.path.exists(os.path.join(args.out_dir, args.out_name)):
        #    print("Video exists! Skipping..")
        #    continue
        
        print(f"=== {i}/{len(videos)}: {video}")
        t = time.time()
        asyncio.run(main_async(args))
        print(f"Elapsed: {time.time() - t:.1f}s")

if __name__ == "__main__":
    main()
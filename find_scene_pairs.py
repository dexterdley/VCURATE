r"""
Find matching scene types in two gameplay videos with a VLM, then combine them into one comparison video.

  1. Sample: one 2x2 grid of 4 frames per window (--window s long, one every --stride s), chunk by chunk
  2. Tag:    the VLM puts each window in one category (driving, gunfight, aerial, ...) and rates
             its excitement 1-5. Answers are cached in <out_dir>/<name>_scenes.jsonl, so a stopped run
             resumes and later runs (other chunks, re-planning, re-rendering) re-use them for free.
  3. Merge:  consecutive windows with the same category form a segment
  4. Pair:   for each category found in both videos, the most exciting window of each video; with
             --duration, also the 2nd, 3rd ... best, until the pairs fill the requested length
  5. Render: cut the pairs to clips (clips/A01_driving.mp4 ...) and combine them with combine_highlights.render()

--prompt adds what you want to see (e.g. "car chases and explosions") to the VLM question, so the
excitement rating also reflects it. Each prompt has its own cache file.
--duration sets the output length: 90, 1:30, 1m30s or 1min30s.

Big videos: --chunk_min splits a video into chunks and --a_chunks / --b_chunks choose which ones to tag
("all", "0-4", "0,3,10-12"). A folder of pre-split parts (e.g. gta6/parts/gta6_000.mp4 ...) also works:
each file is one chunk. Only one chunk's grids are in memory at a time.

Usage:
  python find_scene_pairs.py \
    --a "E:\VSLICE_youtube\naraka\sr9Gv_ZQ0rM.mp4" --a_title "Ananta" \
    --b "E:\VSLICE_youtube\gta6\parts\gta6_068.mp4" --b_title "GTA 6" \
    --out_dir "E:\VSLICE_youtube\ananta_vs_gta6" --duration 1min30s --prompt "high-speed action"

plan.json records the picks. The same pipeline has a GUI: the "Auto pair" tab of combine_highlights.py.
"""
import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "api"))
sys.path.insert(0, str(HERE))
from api.vlm_api import VLMAPI, LLMConfig  # noqa: E402
from combine_highlights import STACKED, local_path, probe, render, secs  # noqa: E402

CATEGORIES = ["driving", "gunfight", "aerial", "melee", "cutscene", "exploration", "menu", "other"]
SKIP = {"menu", "other"}   # never paired
CAPTIONS = {"driving": "Driving 飙车场景", "gunfight": "Gunfights 激烈枪战", "aerial": "Aerial 航拍视角",
            "melee": "Melee 近身格斗", "cutscene": "Cutscenes 过场动画", "exploration": "Exploration 自由探索"}
PROMPT = (
    'The 4 frames (left to right, top to bottom) are a {win:g}-second moment from gameplay of the video game "{title}".\n'
    "Classify the moment into exactly one category: {cats}.\n"
    "driving = driving or riding a vehicle on the ground; gunfight = shooting; aerial = flying, gliding or a view "
    "from high in the air; melee = hand-to-hand or blade fighting; cutscene = a non-interactive story scene; "
    "exploration = walking, running or looking around; menu = menus, maps, loading or UI screens.\n"
    "{focus}Then rate how exciting the moment is to watch, from 1 (dull) to 5 (thrilling).\n"
    'Answer with JSON only, like {{"category": "driving", "excitement": 4}}'
)
FOCUS = 'The viewer especially wants to see: "{prompt}". Rate higher the better the moment matches that.\n'
VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi")


def parse_duration(text):
    """'90' | '1:30' | '1m30s' | '1min30s' | '2min' | '45s' -> seconds."""
    t = text.strip().lower().replace(" ", "")
    if re.fullmatch(r"[\d.]+", t):
        return float(t)
    if ":" in t:
        return secs(t)
    m = re.fullmatch(r"(?:([\d.]+)m(?:in(?:ute)?s?)?)?(?:([\d.]+)s(?:ec(?:ond)?s?)?)?", t)
    if not m or not any(m.groups()):
        raise argparse.ArgumentTypeError(f"can't read duration '{text}' (try 90, 1:30 or 1min30s)")
    return float(m[1] or 0) * 60 + float(m[2] or 0)


# ───────────────────────── chunks & frames ─────────────────────────

def make_chunks(src, chunk_min):
    """[(path, start, end)]: each video in a folder is one chunk; a single video is cut every chunk_min minutes."""
    if os.path.isdir(src):
        files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT))
        return [(f, 0.0, probe(f)[0]) for f in files]
    dur, step = probe(src)[0], chunk_min * 60
    return [(src, k * step, min((k + 1) * step, dur)) for k in range(math.ceil(dur / step))]


def pick_chunks(spec, n):
    """'all' | '0-4' | '0,3,10-12' -> sorted chunk indices < n."""
    if not spec or spec == "all":
        return list(range(n))
    keep = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        keep.update(range(int(a), int(b or a) + 1))
    return sorted(k for k in keep if k < n)


def window_starts(c0, c1, win, stride):
    n = int((c1 - c0 - win) // stride) + 1 if c1 - c0 >= win else 0
    return [round(c0 + i * stride, 3) for i in range(n)]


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


# ───────────────────────── VLM tagging ─────────────────────────

def parse_tag(text):
    """(category, excitement) from the model's JSON answer, or None."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    try:
        d = json.loads(m[0]) if m else {}
        cat, exc = str(d.get("category", "")).strip().lower(), int(d.get("excitement", 0))
    except (ValueError, TypeError):
        return None
    return (cat, min(5, max(1, exc))) if cat in CATEGORIES else None


async def ask(api, sem, model, prompt, jpeg, retries=4):
    """Text answer, retrying the gateway's '❌ ...' error strings with backoff; None if they all fail."""
    for attempt in range(retries):
        async with sem:
            resp = await api.infer_vqa(prompt=prompt, image=jpeg, media_type="image/jpeg", model_name=model)
        if resp and not resp.startswith("❌"):
            return resp
        await asyncio.sleep(2 ** attempt)
    return None


def load_cache(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def tag_video(api, model, args, side, log=print):
    """Tag every not-yet-cached window in the chosen chunks of one video; returns all cached records."""
    src, title = local_path(getattr(args, side)), getattr(args, f"{side}_title")
    stride = getattr(args, f"{side}_stride") or args.window
    chunks = make_chunks(src, args.chunk_min)
    keep = pick_chunks(getattr(args, f"{side}_chunks"), len(chunks))
    tag = "_" + hashlib.sha1(args.prompt.encode("utf-8")).hexdigest()[:8] if args.prompt else ""
    cache = os.path.join(args.out_dir, f"{Path(src).stem}_scenes{tag}.jsonl")   # one cache per prompt
    done = {(r["file"], r["t"]) for r in load_cache(cache)}
    todo = [(k, [t for t in window_starts(*chunks[k][1:], args.window, stride) if (chunks[k][0], t) not in done])
            for k in keep]
    n_new = sum(len(ts) for _, ts in todo)
    log(f"[{title}] {len(chunks)} chunks, tagging {len(keep)}: {n_new} new windows "
          f"(~{n_new / 65:.0f} min at ~65 calls/min), {len(done)} cached in {cache}")
    if n_new and not getattr(api, "checked", False):   # fail fast instead of retrying every window
        resp = await api.get_response("Reply with OK.", model_name=model)
        if not resp or resp.startswith("❌"):
            raise RuntimeError(f"VLM API unreachable (VPN / intranet?): {(resp or 'empty answer').splitlines()[0]}")
        api.checked = True
    prompt = PROMPT.format(win=args.window, title=title, cats=", ".join(CATEGORIES),
                           focus=FOCUS.format(prompt=args.prompt) if args.prompt else "")
    sem, failed = asyncio.Semaphore(args.concurrency), 0

    for k, starts in todo:
        if not starts:
            continue
        path = chunks[k][0]
        cap = cv2.VideoCapture(path)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640, cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360
        scale = args.max_side / max(w, h)
        size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        jobs = []   # (t, jpeg): one chunk at a time keeps memory small
        for t in starts:
            frames = window_frames(cap, t, args.window, size)
            if frames:
                jobs.append((t, to_jpeg(make_grid(frames))))
        cap.release()

        with open(cache, "a", encoding="utf-8") as out:
            async def one(t, jpeg):
                nonlocal failed
                tag = parse_tag(await ask(api, sem, model, prompt, jpeg))
                if tag is None:
                    failed += 1   # not cached, so the next run asks again
                    return
                out.write(json.dumps({"file": path, "t": t, "category": tag[0], "excitement": tag[1]}) + "\n")
                out.flush()
            await asyncio.gather(*(one(t, j) for t, j in jobs))
        log(f"[{title}] chunk {k}: {len(jobs)} windows done ({failed} failed so far)")
    in_keep = lambda r: any(r["file"] == chunks[k][0] and chunks[k][1] <= r["t"] < chunks[k][2] for k in keep)
    return [r for r in load_cache(cache) if in_keep(r)]


# ───────────────────────── pairing & rendering ─────────────────────────

def ranked_per_category(records, stride):
    """{category: [record, ...]}: the peak window of every segment of that category, best first
    (most exciting, then longest run of the category)."""
    segs, cur = [], []
    for r in sorted(records, key=lambda r: (r["file"], r["t"])):
        if cur and (r["file"] != cur[-1]["file"] or r["category"] != cur[-1]["category"]
                    or r["t"] - cur[-1]["t"] > stride + 0.01):
            segs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        segs.append(cur)
    ranked = {}
    for seg in segs:
        if seg[0]["category"] not in SKIP:
            peak = max(seg, key=lambda r: r["excitement"])
            ranked.setdefault(seg[0]["category"], []).append(((peak["excitement"], len(seg)), peak))
    return {c: [rec for _, rec in sorted(v, key=lambda x: x[0], reverse=True)] for c, v in ranked.items()}


def cut_clip(src, start, length, out, fps=30):
    """Re-encode [start, start + length) at a constant fps with an exact frame count, so clip lengths add up."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", src, "-t", f"{length:.3f}",
                    "-r", str(fps), "-frames:v", str(round(length * fps)),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", out], check=True)


async def main_async(args, log=print, progress=None):
    """Tag, pair, cut and render; returns (output path, summary, plan). Raises RuntimeError on failure."""
    os.makedirs(args.out_dir, exist_ok=True)
    config = LLMConfig(timeout=args.timeout)
    if os.environ.get("YOUR_API_KEY"):
        config.api_key = os.environ["YOUR_API_KEY"]
    if args.model:
        config.model = args.model
    api = VLMAPI(config)
    try:
        recs = {side: await tag_video(api, config.model, args, side, log) for side in ("a", "b")}
    finally:
        await api.close()

    ranked = {side: ranked_per_category(recs[side], getattr(args, f"{side}_stride") or args.window) for side in ("a", "b")}
    for side in ("a", "b"):
        counts = {}
        for r in recs[side]:
            counts[r["category"]] = counts.get(r["category"], 0) + 1
        log(f"[{getattr(args, f'{side}_title')}] windows per category: {counts}")
    cats = [c for c in CATEGORIES if c in ranked["a"] and c in ranked["b"]]
    if not cats:
        raise RuntimeError("No category was found in both videos; tag more chunks.")

    # How many pairs, and how long each clip: stacked layouts show a pair at once, the others A then B
    per_pair = 1 if args.layout in STACKED else 2
    avail = {c: min(len(ranked["a"][c]), len(ranked["b"][c])) for c in cats}
    n_want = max(1, round(args.duration / (per_pair * args.clip_len))) if args.duration else len(cats)
    picks, rank = [], 0   # (category, rank): every category's best first, then 2nd best, ...
    while len(picks) < n_want and rank < max(avail.values()):
        picks += [(c, rank) for c in cats if avail[c] > rank][:n_want - len(picks)]
        rank += 1
    picks.sort(key=lambda x: (CATEGORIES.index(x[0]), x[1]))   # keep each category's pairs together
    n_clips = per_pair * len(picks)
    if args.duration:   # whole frames at 30 fps; leftover frames go one each to the first clips, so the total is exact
        base, extra = divmod(round(args.duration * 30), n_clips)
        frames = [base + (i < extra) for i in range(n_clips)]
    else:
        frames = [round(args.clip_len * 30)] * n_clips
    lens = [[frames[k * per_pair + j] / 30 for j in range(per_pair)] * (2 // per_pair) for k in range(len(picks))]
    clip_len = max(frames) / 30   # [A, B] seconds per pair; stacked pairs share one length
    if clip_len > args.window:
        log(f"Note: only {len(picks)} pairs found, so clips are {clip_len:.1f}s and run past the tagged "
              f"{args.window:g}s windows; tag more chunks for more pairs.")

    durations = {}
    def clip(rec, length):   # length seconds centred on the window, kept inside the video
        dur = durations.setdefault(rec["file"], probe(rec["file"])[0])
        start = min(max(0.0, rec["t"] + args.window / 2 - length / 2), max(0.0, dur - length))
        return {"file": rec["file"], "start": round(start, 3), "end": round(start + length, 3),
                "excitement": rec["excitement"]}
    plan = [{"pair": k + 1, "category": c, "caption": CAPTIONS.get(c, c),
             "A": clip(ranked["a"][c][r], lens[k][0]), "B": clip(ranked["b"][c][r], lens[k][1])}
            for k, (c, r) in enumerate(picks)]
    plan_path = os.path.join(args.out_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    for p in plan:
        log(f"  pair {p['pair']} {p['caption']:<22} A {p['A']['start']:9.1f}s (exc {p['A']['excitement']})"
              f"   B {os.path.basename(p['B']['file'])} {p['B']['start']:9.1f}s (exc {p['B']['excitement']})")
    log(f"Plan: {plan_path}  ({len(plan)} pairs of {min(frames) / 30:.2f}-{clip_len:.2f}s)")

    clip_dir = os.path.join(args.out_dir, "clips")
    os.makedirs(clip_dir, exist_ok=True)
    files = {"A": [], "B": []}
    for p in plan:
        for j, side in enumerate(("A", "B")):
            out = os.path.join(clip_dir, f"{side}{p['pair']:02d}_{p['category']}.mp4")
            cut_clip(p[side]["file"], p[side]["start"], lens[p["pair"] - 1][j], out)
            files[side].append(out)
        log(f"Cut pair {p['pair']}/{len(plan)}")
    out_path, msg = render(files["A"], "", "", args.a_title, files["B"], "", "", args.b_title,
                           args.layout, True, "Shortest (cut the longer one)", 854, 480, 40, "", "Middle",
                           "Both", args.orig_vol, args.music, None, args.music_vol, 0.5,
                           os.path.join(args.out_dir, args.out_name),
                           pair_caps=[p["caption"] for p in plan], progress=progress or (lambda *a, **k: None))
    return out_path, msg, plan


def build_parser():
    p = argparse.ArgumentParser(description="Pair matching scene types from two videos with a VLM and combine them")
    p.add_argument("--a", required=True, help="Side A video, or a folder of its parts")
    p.add_argument("--a_title", default="Ananta")
    p.add_argument("--b", required=True, help="Side B video, or a folder of its parts")
    p.add_argument("--b_title", default="GTA 6")
    p.add_argument("--out_dir", required=True, help="Cache, plan.json, clips/ and the final video go here")
    p.add_argument("--out_name", default="comparison.mp4")
    p.add_argument("--chunk_min", type=float, default=20, help="Chunk length in minutes for a single video")
    p.add_argument("--a_chunks", default="all", help="Chunks of A to tag: all | 0-4 | 0,3,10-12")
    p.add_argument("--b_chunks", default="all", help="Chunks of B to tag: all | 0-4 | 0,3,10-12")
    p.add_argument("--window", type=float, default=8, help="Seconds per tagged window (4 frames)")
    p.add_argument("--a_stride", type=float, default=None, help="Seconds between window starts in A (default: --window)")
    p.add_argument("--b_stride", type=float, default=None, help="Seconds between window starts in B (default: --window)")
    p.add_argument("--prompt", default="", help='Optional: what you want to see, e.g. "car chases and explosions"')
    p.add_argument("--duration", type=parse_duration, default=None,
                   help="Optional output length: 90, 1:30, 1m30s or 1min30s (default: one pair per category)")
    p.add_argument("--clip_len", type=float, default=6,
                   help="Seconds per clip; with --duration, the target used to choose the number of pairs")
    p.add_argument("--max_side", type=int, default=512, help="Longer side of each frame in the grid")
    p.add_argument("--model", default=None, help="VLM model name (default: LLMConfig default)")
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--layout", default="Top / bottom", help="A combine_highlights layout, e.g. 'Side by side'")
    p.add_argument("--music", default="None", help="Track name from vslice/music (e.g. \"Upbeat pop\"), or None")
    p.add_argument("--music_vol", type=float, default=0.5)
    p.add_argument("--orig_vol", type=float, default=1.0)
    return p


def main():
    args = build_parser().parse_args()
    args.out_dir = local_path(args.out_dir)
    sys.stdout.reconfigure(line_buffering=True)   # show progress even when piped to a log
    t = time.time()
    try:
        _, msg, _ = asyncio.run(main_async(args))
    except RuntimeError as err:
        sys.exit(str(err))
    print(msg.replace("**", ""))
    print(f"Elapsed: {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()

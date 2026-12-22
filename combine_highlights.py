"""
Combine highlights from two sides into one comparison video (GUI, uses ffmpeg).

Each side (e.g. Ananta and GTA 6) has 5 drop boxes (A1-A5, B1-B5) that show each clip's
thumbnail; filled boxes play in box order (empty ones are skipped), optionally followed by
segments cut from one long video. The sides are
then stacked (top/bottom or side by side, playing together) or alternated (top/bottom, A1 B1 A2 B2 ...:
one side plays while the other is paused in gray), and labels, timed captions and audio are added.

Tabs: "Auto pair (VLM)" finds matching scenes in two videos with the VLM and renders them
      (the GUI of find_scene_pairs.py); "Manual" is the drop-box editor described below.

Run:  python combine_highlights.py      then open http://127.0.0.1:7861  (PORT=7862 python ... for another port)

Segments: comma- or newline-separated, in seconds or [h:]mm:ss, e.g.  12-18.5, 1:05-1:20
          Lines printed by generate_edits.py ("[1] 12.0s → 18.5s (6.5s)") can be pasted as is.
Captions: "Caption k" boxes (between the A and B rows) show while pair A_k/B_k plays, in any layout.
          Free captions: one per line, "start-end | text" (output time), or just "text" for the whole video.
Music:    royalty-free upbeat loops are generated into music/ next to this script on first run
          (see make_music.py); any .wav/.mp3 you put in that folder shows up in the list too.
Paths:    Windows paths like E:\\VSLICE_youtube\\gta6\\gta6.mp4 also work under WSL.
"""
import json
import os
import re
import subprocess
import tempfile

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
MUSIC_DIR = os.path.join(HERE, "music")
FONT_CANDIDATES = [  # Microsoft YaHei first so Chinese text renders too
    "/mnt/c/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyhbd.ttc",
    "/mnt/c/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
FONT = next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)
N_SLOTS = 5   # drop boxes per side
LAYOUTS = ["Top / bottom", "Side by side", "Alternate (A1, B1, A2, B2 ...)"]
STACKED = LAYOUTS[:2]   # both sides play at once; in "Alternate" they take turns, top / bottom
ALTERNATE = LAYOUTS[2]
SEG_RE = re.compile(r"(\d[\d:.]*)\s*s?\s*(?:-|→|to)\s*(\d[\d:.]*)")
CAPTION_RE = re.compile(r"^\s*([\d:.]+)\s*-\s*([\d:.]+)\s*\|\s*(.+?)\s*$")
CAPTION_Y = {"Bottom": "h-text_h-40", "Middle": "(h-text_h)/2", "Top": "40"}


def music_tracks():
    """{display name: path} for every audio file in MUSIC_DIR, generating the bundled loops if missing."""
    try:
        from make_music import make_all
        make_all(MUSIC_DIR)
    except ImportError:
        pass   # make_music.py not next to this script: just list what is there
    if not os.path.isdir(MUSIC_DIR):
        return {}
    files = sorted(f for f in os.listdir(MUSIC_DIR) if f.lower().endswith((".wav", ".mp3", ".m4a", ".ogg")))
    return {os.path.splitext(f)[0].replace("_", " ").capitalize(): os.path.join(MUSIC_DIR, f) for f in files}


def local_path(p):
    """Strip quotes; map E:\\x\\y to /mnt/e/x/y when running on Linux/WSL."""
    p = (p or "").strip().strip('"')
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m and os.name != "nt":
        p = f"/mnt/{m[1].lower()}/" + m[2].replace("\\", "/")
    return p


def secs(t):
    s = 0.0
    for part in t.strip(".").split(":"):
        s = s * 60 + float(part)
    return s


def esc(path):
    """Escape a file path for an ffmpeg filter option."""
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                        "-of", "json", path], capture_output=True, text=True)
    info = json.loads(r.stdout or "{}")
    if "format" not in info:
        raise gr.Error(f"Can't read video: {os.path.basename(path)}")
    return float(info["format"]["duration"]), any(s["codec_type"] == "audio" for s in info.get("streams", []))


def side_items(name, files, path, seg_text):
    """[(path, start, end, has_audio, box)]: filled drop boxes in box order (whole clips), then segments of the
    long video (box None)."""
    items = []
    for box, f in enumerate(files or []):
        if f:
            dur, has_audio = probe(f)
            items.append((f, 0.0, dur, has_audio, box))
    path = local_path(path)
    if path:
        if not os.path.exists(path):
            raise gr.Error(f"{name}: file not found: {path}")
        dur, has_audio = probe(path)
        segs = [(secs(a), min(secs(b), dur)) for a, b in SEG_RE.findall(seg_text or "")]
        if not segs:
            if dur > 600:
                raise gr.Error(f"{name}: {os.path.basename(path)} is {dur / 60:.0f} min long, enter segments to cut.")
            segs = [(0.0, dur)]
        for s, e in segs:
            if e <= s:
                raise gr.Error(f"{name}: bad segment {s:.1f}-{e:.1f}s (end before start, or past the video's end).")
        items += [(path, s, e, has_audio, None) for s, e in segs]
    if not items:
        raise gr.Error(f"{name}: drop some clips or give a video path.")
    return items


def render(a_files, a_path, a_segs, a_label, b_files, b_path, b_segs, b_label,
           layout, pair_clips, length_mode, panel_w, panel_h, font_size, captions, caption_pos,
           audio_src, orig_vol, music_choice, music_upload, music_vol, fade, out_path, pair_caps=None,
           progress=gr.Progress()):
    if not FONT:
        raise gr.Error("No font found; add one to FONT_CANDIDATES.")
    W, H = int(panel_w) // 2 * 2, int(panel_h) // 2 * 2   # libx264 needs even sizes
    labels = [a_label.strip() or "Side A", b_label.strip() or "Side B"]
    items = [side_items(labels[0], a_files, a_path, a_segs),
             side_items(labels[1], b_files, b_path, b_segs)]
    pick = min if length_mode.startswith("Shortest") else max
    paired = pair_clips and layout in STACKED and len(items[0]) == len(items[1])
    inputs, graph, text_files, notes = [], [], [], []
    if pair_clips and layout in STACKED and not paired:
        notes.append(f"clip counts differ ({len(items[0])} vs {len(items[1])}), so clips were not paired")

    def drawtext(text, y, x="(w-text_w)/2", enable=None):
        f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        f.write(text)
        f.close()
        text_files.append(f.name)
        opts = (f"drawtext=fontfile='{esc(FONT)}':textfile='{esc(f.name)}':expansion=none:"
                f"fontsize={int(font_size)}:fontcolor=white:borderw=2:bordercolor=black:"
                f"box=1:boxcolor=black@0.45:boxborderw=12:x={x}:y={y}")
        return opts + (f":enable='{enable}'" if enable else "")

    # 1. Target length of every clip, decided up front so ffmpeg never opens a clip it won't show
    lens = [[e - s for _, s, e, *_ in side] for side in items]
    if paired:        # A_k and B_k get the same length
        targets = [[pick(x, y) for x, y in zip(*lens)]] * 2
    elif layout in STACKED:   # both sides fill D: drop/cut clips past D, or freeze the last clip up to D
        D = pick(sum(lens[0]), sum(lens[1]))
        targets = []
        for side in lens:
            out, left = [], D
            for d in side:
                if left > 1e-3:
                    out.append(min(d, left))
                    left -= out[-1]
            out[-1] += left
            targets.append(out)
    else:
        targets = lens

    # Alternate: play order A1 B1 A2 B2 ... by box (a box empty on one side is skipped, long-video segments
    # last). While one side plays, the other holds a gray still: before its first clip the clip's first
    # frame, afterwards the last frame of its latest clip. pauses[p][k] = [seconds before, seconds after].
    pauses = [[[0.0, 0.0] for _ in side] for side in targets]
    order = sorted((it[4] if it[4] is not None else N_SLOTS + k, p, k) for p in (0, 1) for k, it in enumerate(items[p]))
    order = [(p, k) for _, p, k in order]
    if layout == ALTERNATE:
        for p in (0, 1):
            last = None
            for q, k in order:
                if q == p:
                    last = k
                elif last is None:
                    pauses[p][0][0] += targets[q][k]
                else:
                    pauses[p][last][1] += targets[q][k]

    # 2. Every clip: cut, normalise size/fps/audio, add its side's label, fit to its target length T
    clips = [[], []]   # per side: (video label, audio label, duration, box)
    for p in (0, 1):
        label = "," + drawtext(labels[p], 20, x=20) if (a_label, b_label)[p].strip() else ""
        vol = orig_vol if audio_src in ("Both", ("Side A only", "Side B only")[p]) else 0
        for k, T in enumerate(targets[p]):
            path, s, e, has_audio, box = items[p][k]
            d = min(e - s, T)
            before, after = pauses[p][k]
            total = before + T + after   # the clip plus the time it is paused (Alternate only)
            i = inputs.count("-i")
            inputs += ["-ss", f"{s:.3f}", "-t", f"{d:.3f}", "-i", path]
            pad = (f",tpad=start_mode=clone:start_duration={before:.3f}:stop_mode=clone:stop_duration={total - d - before:.3f}"
                   if total > d + 1e-3 else "")
            paused = f"lt(t,{before:.3f})+gte(t,{before + T:.3f})"
            gray = (f",hue=s=0:enable='{paused}',eq=brightness=-0.12:enable='{paused}'"
                    if before + after > 1e-3 else "")
            graph.append(f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
                         f"setsar=1,fps=30,format=yuv420p{pad},trim=0:{total:.3f},setpts=PTS-STARTPTS{gray}{label}[v{p}_{k}]")
            src = f"[{i}:a]" if has_audio else f"anullsrc=r=48000:cl=stereo,atrim=0:{d:.3f},"
            delay = f"adelay=delays={round(before * 1000)}:all=1," if before > 1e-3 else ""
            graph.append(f"{src}aresample=48000,aformat=channel_layouts=stereo,volume={vol},{delay}"
                         f"apad,atrim=0:{total:.3f},asetpts=PTS-STARTPTS[a{p}_{k}]")
            clips[p].append((f"[v{p}_{k}]", f"[a{p}_{k}]", total, box))

    def concat(seq, v_out, a_out):
        graph.append("".join(v + a for v, a, *_ in seq) + f"concat=n={len(seq)}:v=1:a=1{v_out}{a_out}")
        return sum(x[2] for x in seq)

    # 3. Combine the two sides (both lanes have equal length; in Alternate the pauses fill the gaps)
    D = concat(clips[0], "[t0]", "[u0]")
    concat(clips[1], "[t1]", "[u1]")
    graph.append(f"[t0][t1]{'hstack' if layout == 'Side by side' else 'vstack'}=inputs=2[vs]")
    graph.append("[u0][u1]amix=inputs=2:duration=longest:normalize=0[ao]")

    # 4. Captions and fades. Where each box plays in the output: stacked sides run in parallel,
    #    in Alternate the clips take turns.
    spans = {}   # box -> [(start, end)]
    lanes = [[(T, box) for *_, T, box in lane] for lane in clips] if layout in STACKED else \
            [[(targets[p][k], items[p][k][4]) for p, k in order]]
    for lane in lanes:
        t = 0.0
        for T, box in lane:
            if box is not None:
                spans.setdefault(box, []).append((t, t + T))
            t += T
    caps = []   # ([(start, end)], text)
    for box, text in enumerate(pair_caps or []):   # pair caption k shows while A_k and/or B_k play
        if text and text.strip() and box in spans:
            caps.append((spans[box], text.strip()))
    for line in (captions or "").splitlines():
        m = CAPTION_RE.match(line)
        if m:
            caps.append(([(secs(m[1]), secs(m[2]))], m[3]))
        elif line.strip():
            caps.append(([(0.0, D)], line.strip()))
    chain = []
    for j, (sp, text) in enumerate(caps):   # captions shown at the same time stack instead of overlapping
        slot = sum(1 for sp2, _ in caps[:j] if any(a2 < b and a < b2 for a, b in sp for a2, b2 in sp2))
        dy = slot * int(font_size * 1.8)
        chain.append(drawtext(text, CAPTION_Y[caption_pos] + (f"-{dy}" if caption_pos == "Bottom" else f"+{dy}"),
                              enable="+".join(f"gte(t,{a:.3f})*lt(t,{b:.3f})" for a, b in sp)))
    f = min(float(fade), D / 2)
    if f > 0:
        chain.append(f"fade=t=in:st=0:d={f},fade=t=out:st={D - f:.3f}:d={f}")
    graph.append(f"[vs]{','.join(chain) or 'null'}[vout]")

    # 5. Audio: original mix plus optional looped music (an uploaded file wins over the list)
    music = music_upload or music_tracks().get(music_choice)
    audio_fade = f",afade=t=in:st=0:d={f},afade=t=out:st={D - f:.3f}:d={f}" if f > 0 else ""
    if music:
        m = inputs.count("-i")
        inputs += ["-stream_loop", "-1", "-i", music]
        graph.append(f"[{m}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{D:.3f},"
                     f"asetpts=PTS-STARTPTS,volume={music_vol}[am]")
        graph.append(f"[ao][am]amix=inputs=2:duration=first:normalize=0{audio_fade}[aout]")
    else:
        graph.append(f"[ao]anull{audio_fade}[aout]")

    # 6. Encode
    out = local_path(out_path) or os.path.abspath("combined.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", *inputs, "-filter_complex", ";".join(graph),
           "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", out]
    try:
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
            for line in proc.stdout:
                if line.startswith("out_time_us=") and line[12:].strip().isdigit():
                    progress(min(1.0, int(line[12:]) / 1e6 / D), desc="Rendering")
            if proc.wait():
                err.seek(0)
                tail = err.read().decode(errors="replace")[-1500:]
                print(tail)
                raise gr.Error(f"ffmpeg failed:\n{tail}")
    finally:
        for t in text_files:
            os.remove(t)
    order = lambda p: ", ".join(os.path.basename(c[0]) for c in items[p])
    msg = (f"Saved **{out}** ({D:.1f}s)  \n{labels[0]}: {order(0)}  \n{labels[1]}: {order(1)}"
           + "".join(f"  \nNote: {n}" for n in notes))
    return out, msg


def auto_pair(a_title, a_path, a_video, b_title, b_path, b_video, prompt, duration, layout, music, music_vol,
              orig_vol, out_dir, chunk_min, a_chunks, b_chunks, window, a_stride, b_stride, clip_len, concurrency,
              model, progress=gr.Progress()):
    """GUI front end of find_scene_pairs.py: tag both videos with the VLM, pair matching scenes, render."""
    import asyncio
    import find_scene_pairs as fsp   # imported here: it imports this module too
    a, b = a_video or (a_path or "").strip(), b_video or (b_path or "").strip()   # a dropped video wins
    if not a or not b:
        raise gr.Error("Give both videos: drop a file or type a path (a folder of parts also works).")
    args = fsp.build_parser().parse_args(["--a", a, "--b", b, "--out_dir", local_path(out_dir)])
    try:
        args.duration = fsp.parse_duration(duration) if (duration or "").strip() else None
    except Exception as err:
        raise gr.Error(str(err))
    args.a_title, args.b_title, args.prompt = a_title or "A", b_title or "B", (prompt or "").strip()
    args.layout, args.music, args.music_vol, args.orig_vol = layout, music, music_vol, orig_vol
    args.chunk_min, args.a_chunks, args.b_chunks = chunk_min, a_chunks or "all", b_chunks or "all"
    args.window, args.clip_len, args.concurrency = window, clip_len, int(concurrency)
    args.a_stride, args.b_stride, args.model = a_stride or None, b_stride or None, (model or "").strip() or None
    lines = []

    def log(msg):
        lines.append(msg)
        progress(None, desc=msg[:90])

    try:
        out, msg, _ = asyncio.run(fsp.main_async(args, log, progress))
    except (RuntimeError, subprocess.CalledProcessError) as err:
        raise gr.Error(str(err))
    lines.append(msg.replace("**", "").replace("  \n", "\n"))
    return out, "\n".join(lines)


ZH = {   # Chinese text for option values (the values themselves stay English)
    "Top / bottom": "上下", "Side by side": "左右", "Alternate (A1, B1, A2, B2 ...)": "交替（A1、B1、A2、B2……）",
    "Shortest (cut the longer one)": "取最短（截断较长的）", "Longest (freeze the shorter one)": "取最长（定格较短的）",
    "Bottom": "底部", "Middle": "中间", "Top": "顶部",
    "Both": "两侧", "Side A only": "仅 A 侧", "Side B only": "仅 B 侧", "None": "无",
    "Upbeat pop": "欢快流行", "Energetic edm": "动感电音", "Funny quirky": "俏皮搞怪", "Upbeat funk": "欢快放克",
}


def build_ui():
    tracks = music_tracks()
    texts = {}   # component -> {property: (English, Chinese)}, switched by the language toggle

    def tr(comp, en, zh, prop="label"):
        texts.setdefault(comp, {})[prop] = (en, zh)
        if prop != "choices":
            setattr(comp, prop, en)   # English until the toggle is switched
        return comp

    def pick(cls, names, en, zh, **kw):   # Radio / Dropdown whose option names are translated too
        en_ch, zh_ch = [(n, n) for n in names], [(ZH.get(n, n), n) for n in names]
        return tr(tr(cls(en_ch, label=en, **kw), en, zh), en_ch, zh_ch, "choices")

    with gr.Blocks(title="Combine highlights") as demo:
        with gr.Row():
            title = tr(gr.Markdown("## Combine highlights"), "## Combine highlights", "## 高光合成", "value")
            lang = gr.Radio(["English", "中文"], value="English", label="Language / 语言", scale=0, min_width=220)
        with tr(gr.Tab("Auto pair"), "Auto pair", "自动配对"):
            tr(gr.Markdown(), "The VLM tags both videos by scene type (driving, gunfights, aerial ...), pairs the best "
               "matching moments and renders them. Answers are cached in the output folder, so re-runs with the same "
               "prompt are free. Needs access to the VLM API.",
               "VLM 按场景类型（驾驶、枪战、空中……）标注两个视频，配对最匹配的片段并合成视频。结果缓存在输出文件夹中，"
               "相同提示词再次运行不会重复调用。需要能访问VLM API。", "value")
            with gr.Row():
                sides = []
                for s, title_, path in (("A", "Ananta", r"E:\VSLICE_youtube\naraka\sr9Gv_ZQ0rM.mp4"),
                                        ("B", "GTA 6", r"E:\VSLICE_youtube\gta6\parts\gta6_044.mp4")):
                    with gr.Column():
                        sides += [tr(gr.Textbox(value=title_), f"Side {s} title", f"{s} 侧标题"),
                                  tr(gr.Textbox(value=path), f"Side {s} path (a video, or a folder of parts)",
                                     f"{s} 侧路径（视频文件，或分段文件夹）"),
                                  tr(gr.Video(sources=["upload"], height=200), "... or drop a video (overrides the path)",
                                     "……或拖入视频（优先于路径）")]
            with gr.Row():
                prompt = tr(gr.Textbox(scale=3, value="Combat gunfights, explosions and Aerial gameplay"),
                            "What to look for (optional)", "想看的内容（可选）")
                duration = tr(gr.Textbox(value="1min30s"), "Output length (optional: 90, 1:30, 1min30s)",
                              "输出时长（可选：90、1:30、1min30s）")
            with gr.Row():
                layout = pick(gr.Radio, LAYOUTS, "Layout", "布局", value=LAYOUTS[0])
                music = pick(gr.Dropdown, ["None", *tracks], "Music", "音乐", value="None")
                music_vol = tr(gr.Slider(0, 2, value=0.5, step=0.05), "Music volume", "音乐音量")
                orig_vol = tr(gr.Slider(0, 2, value=1.0, step=0.05), "Original volume", "原声音量")
            out_dir = tr(gr.Textbox(value=r"E:\VSLICE_youtube\ananta_vs_gta6"),
                         "Output folder (cache, plan.json, clips/ and the video)", "输出文件夹（缓存、plan.json、clips/ 和视频）")
            with tr(gr.Accordion("Advanced: chunking and sampling", open=False),
                    "Advanced: chunking and sampling", "高级：分块与采样"):
                with gr.Row():
                    chunk_min = tr(gr.Number(value=20), "Chunk length (min, single video)", "分块时长（分钟，单个视频）")
                    a_chunks = tr(gr.Textbox(value="all"), "Side A chunks (all | 0-4 | 0,3,10-12)", "A 侧分块（all | 0-4 | 0,3,10-12）")
                    b_chunks = tr(gr.Textbox(value="all"), "Side B chunks", "B 侧分块")
                with gr.Row():
                    window = tr(gr.Number(value=8), "Window (s, 4 frames each)", "窗口（秒，每个 4 帧）")
                    a_stride = tr(gr.Number(value=0), "Side A stride (s, 0 = window)", "A 侧步长（秒，0 = 窗口）")
                    b_stride = tr(gr.Number(value=0), "Side B stride (s, 0 = window)", "B 侧步长（秒，0 = 窗口）")
                    clip_len = tr(gr.Number(value=6), "Target clip length (s)", "目标片段时长（秒）")
                    concurrency = tr(gr.Number(value=5, precision=0), "Parallel VLM calls", "VLM 并发数")
                    model = tr(gr.Textbox(value=""), "VLM model (empty = default)", "VLM 模型（留空 = 默认）")
            go = tr(gr.Button("Generate", variant="primary"), "Generate", "开始生成", "value")
            auto_video = tr(gr.Video(), "Result", "结果")
            auto_log = tr(gr.Textbox(lines=8), "Log", "日志")
            go.click(auto_pair, [*sides, prompt, duration, layout, music, music_vol, orig_vol, out_dir, chunk_min,
                                 a_chunks, b_chunks, window, a_stride, b_stride, clip_len, concurrency, model],
                     [auto_video, auto_log])

        with tr(gr.Tab("Manual"), "Manual", "手动剪辑"):
            tr(gr.Markdown(), "Drop a clip into each box, choose a layout, add text and music.",
               "在每个框中拖入片段，选择布局，添加文字和音乐。", "value")
            c, slots = {}, {}   # c: render() argument name -> component; slots: side -> its drop boxes
            for s, name, name_zh, label in (("a", "Side A (top / left / first)", "A 侧（上 / 左 / 先）", "Ananta"),
                                            ("b", "Side B (bottom / right / second)", "B 侧（下 / 右 / 后）", "GTA 6")):
                with gr.Row():
                    tr(gr.Markdown(), f"### {name}", f"### {name_zh}", "value")
                    c[f"{s}_label"] = tr(gr.Textbox(value=label), "Label (shown on its clips; empty = none)",
                                         "标签（显示在该侧片段上；留空 = 不显示）")
                with gr.Row():
                    slots[s] = [gr.Video(label=f"{s.upper()}{k + 1}", sources=["upload"], height=180)
                                for k in range(N_SLOTS)]
                if s == "a":   # shared caption per pair, between the A and B rows
                    with gr.Row():
                        pair_boxes = [tr(tr(gr.Textbox(), f"Caption {k + 1} (A{k + 1} + B{k + 1})",
                                            f"字幕 {k + 1}（A{k + 1} + B{k + 1}）"),
                                         "shown while this pair plays", "该组播放时显示", "placeholder")
                                      for k in range(N_SLOTS)]
                S = s.upper()
                with tr(gr.Accordion("", open=False),
                        f"Side {S}: also cut segments from one long video (played after the boxes)",
                        f"{S} 侧：另从一个长视频截取片段（在框之后播放）"):
                    c[f"{s}_path"] = tr(gr.Textbox(placeholder=r"E:\VSLICE_youtube\gta6\gta6.mp4"), "Video path", "视频路径")
                    c[f"{s}_segs"] = tr(gr.Textbox(lines=2, placeholder="1227-1240, 40:00-40:12"), "Segments", "片段")
            with gr.Row():
                c["layout"] = pick(gr.Radio, LAYOUTS, "Layout", "布局", value=LAYOUTS[0])
                c["pair_clips"] = tr(gr.Checkbox(value=True),
                                     "Pair clips: A1 plays with B1, A2 with B2 ... (stacked layouts)",
                                     "配对片段：A1 与 B1 同时播放，A2 与 B2 ……（上下 / 左右布局）")
                c["length_mode"] = pick(gr.Radio, ["Shortest (cut the longer one)", "Longest (freeze the shorter one)"],
                                        "When lengths differ", "时长不同时", value="Shortest (cut the longer one)")
            with gr.Row():
                c["panel_w"] = tr(gr.Number(value=854, precision=0), "Panel width", "画面宽度")
                c["panel_h"] = tr(gr.Number(value=480, precision=0), "Panel height", "画面高度")
                c["font_size"] = tr(gr.Slider(16, 96, value=40, step=2), "Font size", "字号")
                c["caption_pos"] = pick(gr.Radio, list(CAPTION_Y), "Caption position", "字幕位置", value="Middle")
            c["captions"] = tr(gr.Textbox(lines=3, placeholder="0-3 | Ananta vs GTA 6\n3-10 | Driving"),
                               "Captions (one per line: 'start-end | text', or 'text' for the whole video)",
                               "字幕（每行一条：'开始-结束 | 文字'，或只写 '文字' 表示全程显示）")
            with gr.Row():
                c["audio_src"] = pick(gr.Radio, ["Both", "Side A only", "Side B only", "None"], "Original audio", "原声",
                                      value="Both")
                c["orig_vol"] = tr(gr.Slider(0, 2, value=1.0, step=0.05), "Original volume", "原声音量")
                c["fade"] = tr(gr.Slider(0, 3, value=0.5, step=0.1), "Fade in/out (s)", "淡入 / 淡出（秒）")
            with gr.Row():
                with gr.Column():
                    c["music_choice"] = pick(gr.Dropdown, ["None", *tracks], "Music (loops to fit)", "音乐（自动循环）",
                                             value="None")
                    c["music_vol"] = tr(gr.Slider(0, 2, value=0.5, step=0.05), "Music volume", "音乐音量")
                music_preview = tr(gr.Audio(interactive=False), "Preview", "试听")
                c["music_upload"] = tr(gr.File(type="filepath", file_types=["audio"]),
                                       "Or drop your own music (overrides the list)", "或拖入自己的音乐（优先于列表）")
            c["music_choice"].change(lambda x: tracks.get(x), c["music_choice"], music_preview)
            c["out_path"] = tr(gr.Textbox(value=r"E:\VSLICE_youtube\combined.mp4"), "Output path", "输出路径")
            run = tr(gr.Button("Render", variant="primary"), "Render", "渲染", "value")
            status = gr.Markdown()
            video = tr(gr.Video(), "Result", "结果")

            def render_ui(data, progress=gr.Progress()):
                """Gradio passes a set of inputs as one dict {component: value}; map it to render()'s arguments."""
                return render(a_files=[data[v] for v in slots["a"]], b_files=[data[v] for v in slots["b"]],
                              pair_caps=[data[t] for t in pair_boxes],
                              **{k: data[comp] for k, comp in c.items()}, progress=progress)

            run.click(render_ui, {*c.values(), *slots["a"], *slots["b"], *pair_boxes}, [video, status])

        comps = list(texts)

        def set_language(choice):
            k = int(choice == "中文")
            return [gr.update(**{prop: pair[k] for prop, pair in texts[comp].items()}) for comp in comps]

        lang.change(set_language, lang, comps)
    return demo


if __name__ == "__main__":
    # Local only; allowed_paths lets the player show outputs saved anywhere (e.g. on E:). PORT=7862 to change port.
    build_ui().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7861)),
                      allowed_paths=[os.path.abspath(os.sep)])

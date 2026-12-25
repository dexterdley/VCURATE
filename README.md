# 🎬 VCURATE

A Vision-Language Model selects the best short clips from the source video and rates each proposed segment's importance. The top moments are then cut and joined.

## 📦 What's inside

| Script | What it does |
|---|---|
|  `curate_clip.py` | One video in, one highlight video out. Options: 9:16 phone format, an opening hook, AI voice-over and background music. |
|  `find_scene_pairs.py` | Finds matching scenes in two videos (e.g. two games) and makes a side-by-side comparison video. |
|  `combine_highlights.py` | Web GUI for comparison videos: automatic pairing with the VLM, or drag-and-drop clips by hand. |
|  `make_music.py` | Generates royalty-free music loops into `music/`. |
|  `utils/tts.py` | Qwen3-TTS voice-over worker used by `curate_clip.py --tts True`. |
|  `run.sh` | Example batch run. |

## ⚙️ Setup

Requires Python 3.11 and ffmpeg (`sudo apt install ffmpeg`).

```bash
pip install -r requirements.txt
```

The scene tagging uses closed sourced **Frontier models**, which needs API access. Set your API key

```bash
export YOUR_API_KEY=...
```

As a backup, we provide MiniCPM as the clip finder. **[TBD]**

The voice-over (`--tts True`) runs in its own conda environment; the one-time setup is at the top of `utils/tts.py`.

## ▶️ Usage

✨ Create a highlight video:

```bash
python curate_clip.py --input_video game.mp4 --input_title "My game" \
  --out_dir ./outputs --duration 90 --crop True --prompt "high-speed action"
```

🆚 Make a comparison video of two clips:

```bash
python find_scene_pairs.py --a a.mp4 --a_title "Clip A" --b b.mp4 --b_title "Clip B" \
  --out_dir ./outputs/a_vs_b --duration 1min30s
```

🖥️ Open the GUI:

```bash
python combine_highlights.py   # then open http://127.0.0.1:7861
```

🔧 Useful `curate_clip.py` options:

- `--duration 0`: one clip per category
- `--hook "text"`: your own opening text (default `auto`: the VLM writes it)
- `--tts True --tts_voice Ryan`: spoken narration
- `--bgm Voltaic`: background music from `music/` or any audio file
- `--reuse_plan True`: re-render from `<out_dir>/plan.json` without tagging again

Run any script with `--help` to see all options.

#!/bin/bash
# Replace <id>.mp4 files with 1080p versions. The old file is kept unless the new one is complete.
# Usage: bash redownload_hd.sh animals gaming sports talent
ROOT=${ROOT:-/mnt/e/VSLICE_youtube}
YT=~/anaconda3/envs/VRAG/bin/yt-dlp
TMP=$ROOT/_hd_tmp
mkdir -p "$TMP"

short_side() { ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$1" | awk -F, '{print ($1<$2)?$1:$2}'; }
seconds()    { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1" | cut -d. -f1; }

for dir in "$@"; do
  for old in "$ROOT/$dir"/*.mp4; do
    id=$(basename "$old" .mp4)
    before=$(short_side "$old")
    [ "${before:-0}" -ge 720 ] && continue          # already HD, so you can stop and rerun any time
    new="$TMP/$id.mp4"
    "$YT" -q --no-warnings -S "res:1080,vcodec:h264,acodec:aac" --merge-output-format mp4 \
          --sleep-interval 3 --max-sleep-interval 8 \
          -o "$TMP/%(id)s.%(ext)s" "https://www.youtube.com/watch?v=$id" </dev/null
    after=$(short_side "$new" 2>/dev/null)
    diff=$(( $(seconds "$new" 2>/dev/null || echo 0) - $(seconds "$old") ))
    if [ "${after:-0}" -gt "${before:-0}" ] && [ "${diff#-}" -le 2 ]; then
      mv -f "$new" "$old" && echo "OK    $dir/$id  ${before}p -> ${after}p"
    else
      echo "KEPT  $dir/$id  (new: ${after:-none}, length diff: ${diff}s)"; rm -f "$new"
    fi
  done
done

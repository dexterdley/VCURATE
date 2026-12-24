#!/bin/bash

python curate_clip_api.py --input_video "/mnt/e/VSLICE_youtube/gaming" --input_title "intense high action gameplay" --out_dir ./outputs/gaming --duration 90 --crop True
python curate_clip_api.py --input_video "/mnt/e/VSLICE_youtube/animals" --input_title "various cute animals" --out_dir ./outputs/animals --duration 90 --crop True
python curate_clip_api.py --input_video "/mnt/e/VSLICE_youtube/sports" --input_title "exciting sports highlights" --out_dir ./outputs/sports --duration 90 --crop True
python curate_clip_api.py --input_video "/mnt/e/VSLICE_youtube/talent" --input_title "talent show performances" --out_dir ./outputs/talent --duration 90 --crop True
# python curate_clip_api.py --input_video "/mnt/e/VSLICE_youtube/politics" --input_title "political speeches and debates" --out_dir ./outputs/politics --duration 90 --crop True

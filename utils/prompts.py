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

PROMPT_IMPT = (
    'The 4 frames (left to right, top to bottom) are a {win:g}-second moment from a video about "{title}".\n'
    "First, give a one-sentence overview of what happens, then classify the moment into exactly one category: {cats}.\n"
    "{focus}Then give an importance score from 0.00 to 1.00 for how much this moment belongs in a highlight video:\n"
    "0.0-0.2 = menus, black screens, nothing happening; 0.2-0.4 = ordinary filler; 0.4-0.6 = some interest; "
    "0.6-0.8 = clearly exciting; 0.8-1.0 = one of the best & engaging moments of the whole video.\n"
    "Use two decimals and the full range.\n"
    'Answer with JSON only, like {{"overview": "A hero engages in close combat against enemies in the city", "category": "cute", "importance": 0.47}}'
)

FOCUS = 'The viewer especially wants to see: "{prompt}". Rate higher the better the moment matches that.\n'

HOOK_PROMPT = (
    'A short TikTok highlight video of the game "{title}" shows these moments, in order:\n{video_moments}\n'
    "Write one on-screen hook for its first seconds that makes people keep watching: English, at most 8 words. "
    "Respond with a highly generic and catchy hook text only. No emojis or hashtags."
)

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

BOX_PROMPT = (
    "This image is {w}x{h} pixels. Find the main subject that must stay visible in a vertical crop "
    "(include the opponent in a fight). Ignore the HUD, minimap and subtitles. "
    'Answer with JSON only, in absolute pixels: {{"box": [x1, y1, x2, y2]}}, or {{"box": null}} if there is none.'
)

VOICE_PROMPT = (
    'These are the clips of a short highlight video about "{title}", in order:\n{video_moments}\n'
    "Write spoken commentary in {lang} for about half of them, at most {words} words per line. Write what a top streamer "
    "would exclaim out while watching, not a description. Stay true to the clips. No emojis.\n"
    'Answer with JSON only, like {{"lines": [{{"clip": 1, "text": "..."}}]}}'
)
"""
Generate royalty-free upbeat music loops as WAV files (pure numpy synthesis, no samples).

    python vslice/make_music.py [out_dir]        (default: vslice/music/)

Writes 16-bar loops that repeat seamlessly. File names use generate_edits.py's mood tags,
so `--music_dir vslice/music` works there too:
    upbeat_pop.wav     120 BPM  drums, bass, piano stabs, lead
    energetic_edm.wav  128 BPM  four-on-the-floor, pumping pads, plucks
    funny_quirky.wav   140 BPM  chiptune square-wave arps
    upbeat_funk.wav    105 BPM  syncopated drums, slap-style bass, stabs
"""
import os
import sys
import wave

import numpy as np

SR = 44100
SEMI = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
rng = np.random.default_rng(7)


def hz(note, octave, shift=0):
    return 440.0 * 2 ** ((SEMI[note] + shift + 12 * (octave + 1) - 69) / 12)


def chord(root, minor, octave):
    """Root, third, fifth (Hz)."""
    return [hz(root, octave), hz(root, octave, 3 if minor else 4), hz(root, octave, 7)]


def tone(freq, dur, shape="saw", bright=10, attack=0.005, decay=3.0):
    """Additive (alias-free) oscillator with attack/exponential-decay envelope."""
    t = np.arange(int(dur * SR)) / SR
    ks = range(1, bright + 1) if shape == "saw" else range(1, 2 * bright, 2)   # square/tri: odd harmonics
    ks = [k for k in ks if k * freq < SR / 2.2] if shape != "sine" else [1]
    amp = {"saw": lambda k: 1 / k, "square": lambda k: 1 / k, "tri": lambda k: 1 / k ** 2, "sine": lambda k: 1}[shape]
    sig = sum(amp(k) * np.sin(2 * np.pi * k * freq * t) for k in ks)
    env = np.minimum(1, t / attack) * np.exp(-t * decay)
    env[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))   # no clicks at note end
    return sig * env / max(1e-9, np.abs(sig).max())


def kick(punch=1.0):
    t = np.arange(int(0.3 * SR)) / SR
    f = 45 + 120 * punch * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def noise_hit(dur, decay, hp=2):
    n = rng.standard_normal(int(dur * SR))
    for _ in range(hp):                      # crude high-pass: differentiate
        n = np.diff(n, prepend=0)
    t = np.arange(len(n)) / SR
    return n / np.abs(n).max() * np.exp(-t * decay)


def snare():
    t = np.arange(int(0.25 * SR)) / SR
    return 0.7 * noise_hit(0.25, 20, hp=1) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)


class Track:
    def __init__(self, bpm, bars=16):
        self.beat = 60 / bpm
        self.n = int(round(bars * 4 * self.beat * SR))
        self.bus = {b: np.zeros((2, self.n + 2 * SR)) for b in ("drums", "music")}

    def add(self, sig, beat, gain=1.0, pan=0.0, bus="music"):
        i = int(round(beat * self.beat * SR))
        a = (pan + 1) * np.pi / 4
        self.bus[bus][0, i:i + len(sig)] += sig * gain * np.cos(a)
        self.bus[bus][1, i:i + len(sig)] += sig * gain * np.sin(a)

    def render(self, pump=0.0):
        t = np.arange(self.n + 2 * SR) / SR
        side = 1 - pump * np.exp(-(t % self.beat) / 0.09)          # sidechain "pump" on every beat
        mix = self.bus["drums"] + self.bus["music"] * side
        out = mix[:, :self.n].copy()
        out[:, :2 * SR] += mix[:, self.n:]                          # wrap tails so the loop is seamless
        return out / np.abs(out).max() * 0.89


def upbeat_pop():
    tr, prog = Track(120), [("C", 0), ("G", 0), ("A", 1), ("F", 0)]
    melody = [(0, 4), (0.75, 2), (1.5, 1), (2, 2), (3, 0), (3.5, 1)]   # (beat, chord-tone index into 5 tones)
    for bar in range(16):
        b0, (root, mi) = bar * 4, prog[bar % 4]
        for b in (0, 2, 2.5) if bar % 2 else (0, 2):
            tr.add(kick(), b0 + b, 0.9, bus="drums")
        for b in (1, 3):
            tr.add(snare(), b0 + b, 0.5, bus="drums")
        for k in range(8):
            tr.add(noise_hit(0.06, 60), b0 + k / 2, 0.12 if k % 2 else 0.08, pan=0.3, bus="drums")
            tr.add(tone(hz(root, 2, 12 if k % 4 == 3 else 0), 0.3, "saw", 8, decay=6), b0 + k / 2, 0.35)
        for b in (0.5, 1.5, 2.5, 3.5):
            for f in chord(root, mi, 4):
                tr.add(tone(f, 0.3, "tri", 6, decay=8), b0 + b, 0.1, pan=-0.2)
        if bar >= 8:
            tones = chord(root, mi, 5) + [hz(root, 6), hz(root, 6, 3 if mi else 4)]
            for b, j in melody:
                tr.add(tone(tones[j], 0.4, "square", 5, decay=5), b0 + b, 0.1, pan=0.15)
    return tr.render()


def energetic_edm():
    tr, prog = Track(128), [("A", 1), ("F", 0), ("C", 0), ("G", 0)]
    for bar in range(16):
        b0, (root, mi) = bar * 4, prog[bar % 4]
        for b in range(4):
            tr.add(kick(1.2), b0 + b, 1.0, bus="drums")
            tr.add(noise_hit(0.25, 14), b0 + b + 0.5, 0.12, pan=0.25, bus="drums")   # open hat
            tr.add(tone(hz(root, 2), 0.2, "saw", 10, decay=8), b0 + b + 0.5, 0.4)   # offbeat bass
        for b in (1, 3):
            tr.add(snare(), b0 + b, 0.45, bus="drums")
        for f in chord(root, mi, 4):
            tr.add(tone(f, 4 * tr.beat, "saw", 10, attack=0.05, decay=0.3), b0, 0.09)
        if bar >= 8:
            arp = chord(root, mi, 5) + [hz(root, 6)]
            for k in range(16):
                tr.add(tone(arp[k % 4], 0.15, "saw", 8, decay=18), b0 + k / 4, 0.08, pan=0.4 if k % 2 else -0.4)
    return tr.render(pump=0.6)


def funny_quirky():
    tr, prog = Track(140), [("C", 0), ("A", 1), ("F", 0), ("G", 0)]
    for bar in range(16):
        b0, (root, mi) = bar * 4, prog[bar % 4]
        for b in (0, 2):
            tr.add(kick(0.8), b0 + b, 0.7, bus="drums")
        for b in (1, 3):
            tr.add(noise_hit(0.12, 30, hp=1), b0 + b, 0.35, bus="drums")
        for k in range(8):
            tr.add(noise_hit(0.03, 90), b0 + k / 2, 0.08, bus="drums")
            tr.add(tone(hz(root, 2, 7 if k % 2 else 0), 0.2, "square", 6, decay=10), b0 + k / 2, 0.25)
        arp = chord(root, mi, 5) + [hz(root, 6)]
        for k in range(16):
            tr.add(tone(arp[(k if bar % 2 else -k) % 4], 0.12, "square", 7, decay=20), b0 + k / 4, 0.07,
                   pan=-0.3)
        if bar >= 8:
            for b, j in [(0, 0), (1, 2), (1.5, 1), (2, 3), (3, 2)]:
                tr.add(tone(arp[j] * 2, 0.25, "square", 4, decay=7), b0 + b, 0.06, pan=0.3)
    return tr.render()


def upbeat_funk():
    tr, prog = Track(105), [("E", 1), ("A", 0), ("E", 1), ("D", 0)]
    bass = [(0, 0), (0.75, 12), (1.5, 0), (2, 7), (2.5, 12), (3.25, 10)]   # (beat, semitones above root)
    for bar in range(16):
        b0, (root, mi) = bar * 4, prog[bar % 4]
        for b in (0, 0.75, 2.5):
            tr.add(kick(), b0 + b, 0.9, bus="drums")
        for b, g in ((1, 0.5), (3, 0.5), (3.75, 0.15)):
            tr.add(snare(), b0 + b, g, bus="drums")
        for k in range(16):
            tr.add(noise_hit(0.05, 70), b0 + k / 4, 0.1 if k % 2 == 0 else 0.05, pan=0.3, bus="drums")
        for b, s in bass:
            tr.add(tone(hz(root, 2, s), 0.25, "saw", 9, decay=9), b0 + b, 0.4)
        for b in (0.5, 1.25, 2.5, 3.25):
            for f in chord(root, mi, 4):
                tr.add(tone(f, 0.15, "square", 7, decay=14), b0 + b, 0.07, pan=-0.3)
        if bar >= 8:
            for b, s in [(0, 7), (0.5, 10), (1, 12), (2.5, 10), (3, 7)]:
                tr.add(tone(hz(root, 5, s), 0.3, "tri", 5, decay=5), b0 + b, 0.12, pan=0.2)
    return tr.render()


TRACKS = {"upbeat_pop": upbeat_pop, "energetic_edm": energetic_edm,
          "funny_quirky": funny_quirky, "upbeat_funk": upbeat_funk}


def write_wav(path, stereo):
    pcm = (np.clip(stereo.T, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def make_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in TRACKS.items():
        path = os.path.join(out_dir, name + ".wav")
        if not os.path.exists(path):
            write_wav(path, fn())
            print(f"wrote {path}")


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "music"))

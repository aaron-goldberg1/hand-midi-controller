# Hand MIDI Controller

Control Ableton Live effects with hand gestures through a webcam. Uses MediaPipe hand tracking and sends MIDI CC messages over the macOS IAC Driver.

## Gestures

| Gesture | Left hand | Right hand | Values |
|---|---|---|---|
| Pinch (thumb ↔ index) | CC 22 | CC 25 | 0 = pinched, 127 = open |
| Fist | CC 26 | CC 27 | 0 = closed, 127 = open |
| Twist (turn the hand like a dial) | CC 28 | CC 29 | 0 = upright (thumb out), 127 = thumb down |

## Setup (macOS)

```bash
pip install -r requirements.txt
```

1. **Audio MIDI Setup** → Window → Show MIDI Studio → IAC Driver → tick **Device is online**.
2. **Ableton** → Settings → Link, Tempo & MIDI → for IAC Driver (Bus 1) turn on **Remote** (gestures) and **Track** (note pads).
3. **For the note pads:** a MIDI track with a Drum Rack, *MIDI From* set to IAC Driver (Bus 1) and *Monitor* set to **In**.

## Usage

```bash
python3 hand_midi.py
```

To map a gesture: press Cmd+M in Ableton, click a knob, press the gesture's map key, do the gesture, then press Cmd+M again. While mapping, only that gesture sends MIDI (it stops by itself after 10 seconds).

| Key | Action |
|---|---|
| `3` / `4` / `5` | Map left pinch / left fist / left twist |
| `7` / `8` / `9` | Map right pinch / right fist / right twist |
| `0` | Stop mapping |
| `c` | Calibrate the fist: get your hands in view, hold them open, then make a fist (3 s each) |
| `space` | Pause MIDI output |
| `q` | Quit |

The window shows the keys in the top left and MIDI status with live gesture levels in the top right. Hands are drawn as a sketch: slate blue for the left, orange for the right.

## Note pads

Click **+ ADD PAD** in the window and pick the pad's note from C0 to C4. C1 is the first pad of a Drum Rack; notes already used by a pad are marked, and Esc cancels. A red pad then appears on screen: poke it with either index fingertip to play the note, and pull out to end it. Pads can launch clips too, if you map the notes to clips with Cmd+M.

- **Mouse:** drag a pad to move it, drag its bottom-right corner to resize it, and right-click it to delete it. The layout is saved to `pads.json`.
- **No double hits:** the fingertip has to go clearly inside to hit a pad and clearly outside to release it, so jitter at the edge can't retrigger it.
- **Fast pokes:** a poke so fast that the fingertip jumps right over the pad between frames still counts, because the path between the two positions is checked.
- **Silent when needed:** pads are silent while MIDI is paused, while calibrating and while mapping a gesture, and notes are ended on quit so none get stuck.

Every hit plays at velocity 100. Tuning lives at the top of `hand_midi.py`: `PAD_VELOCITY`, `PAD_EDGE` and `PAD_COOLDOWN`.

## Smoothing

Hand tracking jitters slightly from frame to frame, which makes the mapped knobs twitch, so the pinch and twist values are smoothed before they are sent.

Initially I used a fixed smoothing value (an exponential moving average that kept 60% of the previous value each frame). This had two problems:

- **It forced a trade-off.** Heavy smoothing stopped the jitter but made fast pinches lag; light smoothing kept up but let the jitter through.
- **It depended on the camera.** The smoothing was applied per frame, so its feel changed with frame rate. In dim light the webcam drops to ~15 fps, which made the same setting feel noticeably laggier than at 30 fps.

So I switched to a [One-Euro filter](https://gery.casiez.net/1euro/) (Casiez et al., 2012), which adapts to how fast the hand is moving:

- **Hand still:** heavy smoothing, so the value holds steady.
- **Hand moving fast:** the smoothing backs off, so the value follows with little lag.
- **Time-based:** it uses the real time between frames, so it feels the same whatever the frame rate.

In a simulation at 15 fps, a fast pinch settled in about 4 frames instead of 6 with the old smoothing, with less jitter while the hand was still. The filter adds no measurable latency (about 0.06 ms per frame).

Tuning lives at the top of `hand_midi.py`: `PINCH_MIN_CUTOFF` / `TWIST_MIN_CUTOFF` (lower = steadier when still) and `PINCH_BETA` / `TWIST_BETA` (higher = less lag on fast moves).

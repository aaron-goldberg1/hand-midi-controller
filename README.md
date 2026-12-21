# Hand MIDI Controller

Control Ableton Live effects with hand gestures through a webcam. Uses MediaPipe hand tracking and sends MIDI CC messages over the macOS IAC Driver.

## Gestures

| Gesture | Left hand | Right hand | Values |
|---|---|---|---|
| Pinch (thumb ↔ index) | CC 22 | CC 25 | 0 = pinched, 127 = open |
| Fist | CC 26 | CC 27 | 0 = closed, 127 = open |

## Setup (macOS)

```bash
pip install -r requirements.txt
```

1. **Audio MIDI Setup** → Window → Show MIDI Studio → IAC Driver → tick **Device is online**.
2. **Ableton** → Settings → Link, Tempo & MIDI → turn on **Remote** for IAC Driver (Bus 1).

## Usage

```bash
python3 hand_midi.py
```

To map a gesture: press Cmd+M in Ableton, click a knob, press the gesture's learn key, do the gesture, then press Cmd+M again.

| Key | Action |
|---|---|
| `3` / `4` | Solo left pinch / left fist for mapping |
| `7` / `8` | Solo right pinch / right fist for mapping |
| `0` | Un-solo |
| `space` | Freeze MIDI output |
| `q` | Quit |

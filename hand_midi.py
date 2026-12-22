"""
Hand-gesture MIDI controller for Ableton (or any DAW).

Watches up to two hands through the webcam with MediaPipe and turns gestures
into MIDI CC messages on channel 1, sent through the macOS IAC Driver:

                                    Left hand   Right hand
  Pinch (thumb tip <-> index tip)    CC 22       CC 25     0 = pinched, 127 = wide open
  Fist  (fingers curled)             CC 26       CC 27     0 while closed, 127 while open
  Twist (turn hand like a dial)      CC 28       CC 29     0 = upright (thumb out), 127 = thumb down

The fist is judged against your own hand: press c to calibrate (get your hands
in view, hold them open, then make a fist, 3 seconds each). It's saved to calibration.json.
Once closed, lifting one finger keeps it closed; most fingers must open.

Note pads: click "+ ADD PAD" in the window for a red box on screen. Poking it
with either index fingertip plays a note (velocity 100); pulling
out ends it. Drag a pad to move it, drag its corner to resize it, right-click
to delete it. Adding a pad first opens a note picker (C0 to C4; C1 is the
first pad of an Ableton Drum Rack). Pads are saved to pads.json.

In the window the left hand is drawn in slate blue and the right hand in orange.
The keys are listed top left, and the top-right panel shows whether MIDI is
live and a small level bar for each hand's gestures.

One-time setup (macOS):
  1. pip install -r requirements.txt
  2. Open "Audio MIDI Setup" -> Window -> Show MIDI Studio -> double-click
     "IAC Driver" -> tick "Device is online".
  3. Ableton -> Settings -> Link, Tempo & MIDI -> for the input
     "IAC Driver (Bus 1)" turn on "Remote" (gestures) and "Track" (pads).
  4. For the pads: a MIDI track with a Drum Rack, its MIDI From set to
     "IAC Driver (Bus 1)" and Monitor set to In.

Mapping a gesture to an Ableton knob:
  1. Cmd+M in Ableton, then click the knob.
  2. Click the Hand MIDI window and press the gesture's learn key. This "solos"
     it: only that gesture sends MIDI, so Ableton can't grab the wrong one
     (making a fist also changes the pinch reading, for example).
  3. Do the gesture. The knob gets a label such as "1/27".
  4. Cmd+M to leave map mode, then 0 to un-solo (it also ends by itself
     after 10 seconds). While soloed, every other gesture is silent.

Keys (press them with the Hand MIDI window focused):
  3, 4, 5   solo left pinch / left fist / left twist
  7, 8, 9   solo right pinch / right fist / right twist
  0      un-solo now, so every gesture sends again
  c      calibrate the fist (MIDI is paused while calibrating)
  space  freeze / unfreeze all MIDI output
  q      quit
"""
import copy
import csv
import json
import math
import os
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import random

import cv2
import mediapipe as mp
import mido
import numpy as np
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # skip pygame's hello message
import pygame
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- Files and MIDI output ---------------------------------------------------
MODEL_PATH = "hand_landmarker.task"  # MediaPipe hand model, next to this script
MIDI_PORT_HINT = "IAC"   # use the first MIDI output whose name contains this
MIDI_CHANNEL = 0         # mido counts channels 0-15, so 0 is "channel 1"

# --- Hand landmarks ------------------------------------------------------------
# MediaPipe finds 21 points per hand: 0 = wrist, 4 = thumb tip, 8 = index tip,
# 9 = middle-finger knuckle, 12 = middle tip, 16 = ring tip, 20 = pinky tip.
# Pairs of points joined by a line when drawing the hand skeleton:
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
FINGER_TIPS = [8, 12, 16, 20]  # index, middle, ring, pinky (thumb not used)

# --- Gestures -> MIDI ------------------------------------------------------------
# CC number for each gesture of each hand
CCS = {
    "Left":  {"pinch": 22, "fist": 26, "twist": 28},
    "Right": {"pinch": 25, "fist": 27, "twist": 29},
}
# Learn keys: pressing one solos that gesture for MIDI mapping (see top of file)
LEARN_KEYS = {
    ord("3"): ("Left", "pinch"), ord("4"): ("Left", "fist"), ord("5"): ("Left", "twist"),
    ord("7"): ("Right", "pinch"), ord("8"): ("Right", "fist"), ord("9"): ("Right", "twist"),
}

# --- Tuning ----------------------------------------------------------------------
PINCH_MIN_CUTOFF = 1.0   # One-Euro smoothing when the hand is still: lower = steadier but laggier
PINCH_BETA = 1.0         # how much fast movement cuts the smoothing: higher = less lag on quick pinches
PINCH_MIN = 0.15     # thumb-index gap / hand size that counts as fully pinched (0)
PINCH_MAX = 1.1      # ... and as fully open (127)
TWIST_MIN_DEG = 10   # twist (degrees from upright, toward thumb-down) that still sends 0, so a slight lean does nothing
TWIST_MAX_DEG = 80   # twist that sends 127 (thumb pointing down is about 90)
TWIST_MIN_CUTOFF = 1.0   # One-Euro settings for twist, same meaning as the pinch ones
TWIST_BETA = 1.0
FIST_HOLD_FRAMES = 3     # frames in a row a fist must be seen before it counts as closed
RELEASE_FRAMES = 3       # frames in a row an open hand must be seen before it counts as open
SOLO_SECONDS = 10        # a learn-key solo switches itself off after this long

# Fist detection uses "openness": average fingertip-to-wrist distance / hand size.
# Calibration (key c) records your own fist and open-hand openness, and the
# thresholds below are fractions of the way between them (0 = your fist, 1 = your open hand).
FIST_CLOSE_AT = 0.35     # a fist closes when openness drops below this ...
FIST_OPEN_AT = 0.65      # ... and only opens again above this, so lifting one finger keeps it closed
DEFAULT_CALIBRATION = {"fist": 0.9, "open": 1.8}  # typical hand, used until you calibrate
CALIBRATION_FILE = Path("calibration.json")       # your saved calibration (not in git)
CALIBRATION_STEPS = [    # (step, on-screen instruction), in order
    ("ready", "Make sure your hands are in view"),
    ("open",  "Open your hand(s)"),
    ("fist",  "Make a fist"),
]
CALIBRATION_SECONDS = 3  # length of each calibration step
CALIBRATION_SETTLE = 1.0 # seconds at the start of the open and fist steps to change pose (not recorded)

# Note pads: boxes on screen that play a note when an index fingertip goes in.
PADS_FILE = Path("pads.json")  # your pad layout, saved after every edit (not in git)
NOTE_PICKER_LOW = 24     # lowest note offered when adding a pad: 24 = C0 (36 = C1, the first Drum Rack pad)
NOTE_PICKER_HIGH = 72    # highest: 72 = C4
PAD_SIZE = 0.15          # side of a new pad, as a fraction of the frame height
PAD_MIN_SIZE = 0.05      # smallest a pad can be resized to, same units
PAD_EDGE = 0.08          # to hit, the fingertip must be this far inside the pad; to release, this
                         # far outside (fraction of the pad's size), so edge jitter can't retrigger it
PAD_COOLDOWN = 0.08      # seconds after a hit before the same pad can sound again
PAD_VELOCITY = 100       # how hard every pad hit plays (1-127)
HANDLE_PX = 18           # size of the resize corner, in pixels

# --- Colour scheme: deep navy + warm orange ---------------------------------------
# OpenCV colours are (Blue, Green, Red), so each is written as BGR with the
# usual RGB in the comment.
NAVY = (46, 22, 10)          # RGB 10, 22, 46   panel backgrounds
NAVY_LINE = (125, 75, 38)    # RGB 38, 75, 125  panel outlines, dividers, keycaps
NAVY_UNLIT = (62, 50, 40)    # RGB 40, 50, 62   unlit bar segments (dark slate)
BLUE = (165, 132, 104)       # RGB 104, 132, 165 deep grey-blue: the left hand
GREEN = (130, 210, 90)       # RGB 90, 210, 130  the "MIDI LIVE" indicator
ORANGE = (46, 122, 238)      # RGB 238, 122, 46  sleek burnt orange: the right hand, titles, highlights
RED = (70, 70, 225)          # RGB 225, 70, 70   note pads
TEXT = (250, 245, 240)       # near-white main text
TEXT_DIM = (205, 180, 155)   # RGB 155, 180, 205 secondary text (blue-grey)

HAND_COLORS = {"Left": BLUE, "Right": ORANGE}


def clamp01(v):
    """Limit v to the range 0-1."""
    return max(0.0, min(1.0, v))


def rescale(v, lo, hi):
    """Map v from the range lo-hi onto 0-1 (lo -> 0, hi -> 1), clamped."""
    return clamp01((v - lo) / (hi - lo))

def smoothing_alpha(cutoff, dt):
    """Blend amount (0-1) for a low-pass filter with this cutoff (Hz), given dt seconds since the last frame."""
    tau = 1/ (2 * math.pi * cutoff)
    alpha = 1/ (1+tau/dt)
    return alpha


class OneEuroFilter:
    """Smooths one value: very steady when it's still, quick to follow when it moves fast."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        # Settings (fixed once the filter is made)
        self.min_cutoff = min_cutoff  # cutoff in Hz when still: lower = steadier but laggier
        self.beta = beta              # how much speed raises the cutoff: higher = less lag on fast moves
        self.d_cutoff = d_cutoff      # cutoff for smoothing the speed estimate itself

        # Memory (changes every frame)
        self.x_prev = None   # last smoothed value; None = no reading yet
        self.dx_prev = 0.0   # last smoothed speed (value change per second)
        self.t_prev = None   # time of the last reading, from time.perf_counter()

    def __call__(self, x, t):
        """Take a raw reading x at time t (seconds) and return the smoothed value."""
        # First reading: nothing to blend with yet, so pass it through and remember it
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        # 1. Real time since the last reading
        dt = t - self.t_prev
        if dt <= 0:              # same or earlier timestamp: can't measure speed, keep last output
            return self.x_prev

        # 2. Speed: how fast the value is changing (units per second)
        dx = (x - self.x_prev) / dt

        # 3. Smooth the speed so one noisy frame can't spike the cutoff
        a_d = smoothing_alpha(self.d_cutoff, dt)
        dx_smooth = a_d * dx + (1 - a_d) * self.dx_prev

        # 4. Cutoff rises with speed: still -> min_cutoff (steady), fast -> higher (follows quickly)
        cutoff = self.min_cutoff + self.beta * abs(dx_smooth)

        # 5. Smooth the value with that cutoff (same blend as the old EMA, but alpha changes)
        a = smoothing_alpha(cutoff, dt)
        x_smooth = a * x + (1 - a) * self.x_prev

        # Remember for next frame
        self.x_prev = x_smooth
        self.dx_prev = dx_smooth
        self.t_prev = t
        return x_smooth

    def reset(self):
        """Forget the past, so the next reading is used as-is (e.g. after the hand leaves view)."""
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None



def open_midi_port():
    """Open the IAC Driver MIDI output, or stop with a message saying how to enable it."""
    names = mido.get_output_names()
    for name in names:
        if MIDI_PORT_HINT.lower() in name.lower():
            print(f"Sending MIDI to: {name}")
            return mido.open_output(name)
    raise SystemExit(
        f"No MIDI output containing '{MIDI_PORT_HINT}' found.\n"
        f"Available outputs: {names or 'none'}\n"
        "Enable the IAC Driver in Audio MIDI Setup (see top of this file)."
    )


def hand_twist(lm, w, h):
    """How far the hand is turned like a dial, in degrees: 0 = upright, about 90 = thumb down.

    The hand's axis runs from the wrist (0) to the middle knuckle (9), and its
    angle on screen says how far the hand has turned. Which way counts as
    positive depends on which side the thumb is on, found from the line across
    the knuckles (pinky 17 -> index 5): leaning the fingers toward the thumb's
    side swings the thumb down. So it works for either hand, palm or back to
    the camera. Turning the other way (thumb up) gives a negative angle.
    """
    # In pixels, since normalized x and y are fractions of different lengths
    ux, uy = (lm[9].x - lm[0].x) * w, (lm[9].y - lm[0].y) * h    # wrist -> middle knuckle
    ax, ay = (lm[5].x - lm[17].x) * w, (lm[5].y - lm[17].y) * h  # pinky knuckle -> index knuckle

    # Angle of the axis from straight up: 0 = upright, + = leaning right on screen.
    # Screen y grows downward, so "up" is -uy.
    angle = math.degrees(math.atan2(ux, -uy))

    # Cross product of the axis and the knuckle line: its sign says whether the
    # thumb is on the hand's left or right, and it doesn't change as the hand turns
    thumb_side = 1 if ux * ay - uy * ax > 0 else -1
    return angle * thumb_side


class HandState:
    """What the program remembers about one hand between frames.

    Holds the smoothed pinch and twist values (0-1), the debounced fist state
    and this hand's fist calibration.
    """

    def __init__(self, calibration):
        self.values = {"pinch": 0.0, "twist": 0.0}  # 0-1; kept when the hand leaves view
        self.filters = {  # one One-Euro filter per smoothed value, to remove jitter
            "pinch": OneEuroFilter(PINCH_MIN_CUTOFF, PINCH_BETA),
            "twist": OneEuroFilter(TWIST_MIN_CUTOFF, TWIST_BETA),
        }
        self.twist_deg = 0.0      # this frame's raw twist in degrees, shown in the panel
        self.calibration = calibration  # {"fist": openness of your fist, "open": of your open hand}
        self.openness = None      # this frame's raw openness, recorded during calibration
        self.fist_closed = False  # debounced fist state; this is what gets sent
        self.fist_frames = 0      # fist frames seen in a row
        self.open_frames = 0      # open-hand frames seen in a row

    def update(self, lm, w, h, t):
        """Measure this frame's landmarks (t = frame time in seconds).

        Returns the raw (not debounced) fist reading.
        """
        # Pinch: thumb-to-index gap divided by hand size (wrist to knuckle 9),
        # so it reads the same near or far from the camera. Distances are in
        # pixels because normalized x and y are fractions of different lengths.
        def dist(a, b):
            return math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h)
        palm_size = dist(0, 9) or 1.0  # avoid dividing by zero
        raw_pinch = rescale(dist(4, 8) / palm_size, PINCH_MIN, PINCH_MAX)

        # Twist: turning the hand like a dial, from upright (thumb out) toward
        # thumb-down. See hand_twist() for how the angle is measured.
        self.twist_deg = hand_twist(lm, w, h)
        raw_twist = rescale(self.twist_deg, TWIST_MIN_DEG, TWIST_MAX_DEG)

        # Smoothing: One-Euro filters, steady when the hand is still, quick when it moves
        self.values["pinch"] = self.filters["pinch"](raw_pinch, t)
        self.values["twist"] = self.filters["twist"](raw_twist, t)

        # Openness: average fingertip-to-wrist distance over hand size. Curled
        # fingers pull the tips in, so a fist reads low and an open hand high.
        self.openness = sum(dist(0, tip) for tip in FINGER_TIPS) / (len(FINGER_TIPS) * palm_size)

        # Where this sits between your calibrated fist (0) and open hand (1).
        # Two thresholds: a closed fist needs most fingers out to open again,
        # so lifting one finger doesn't count as open.
        cal = self.calibration
        frac = (self.openness - cal["fist"]) / (cal["open"] - cal["fist"])
        is_fist = frac < (FIST_OPEN_AT if self.fist_closed else FIST_CLOSE_AT)

        # Debounce: closed only after FIST_HOLD_FRAMES fist frames in a row, open again
        # only after RELEASE_FRAMES open frames in a row, so one bad frame can't flip it
        if is_fist:
            self.fist_frames += 1
            self.open_frames = 0
            if self.fist_frames >= FIST_HOLD_FRAMES:
                self.fist_closed = True
        else:
            self.open_frames += 1
            self.fist_frames = 0
            if self.open_frames >= RELEASE_FRAMES:
                self.fist_closed = False
        return is_fist

    def lost(self):
        """Called each frame this hand isn't visible.

        Keeps the last pinch and twist so their knobs stay where they were, but
        releases the fist so an effect can't get stuck off.
        """
        for f in self.filters.values():
            f.reset()  # start fresh when the hand comes back
        self.openness = None
        self.fist_closed = False
        self.fist_frames = 0
        self.open_frames = 0

    def midi_values(self):
        """Current values as MIDI numbers 0-127, e.g. {"pinch": 13, "twist": 64, "fist": 127}."""
        out = {k: int(round(v * 127)) for k, v in self.values.items()}
        out["fist"] = 0 if self.fist_closed else 127
        return out


def assign_sides(result):
    """Return [(side, landmarks), ...] with at most one Left and one Right.

    With two hands visible, go by screen position (the frame is mirrored, so the
    hand on the left of the screen is the user's left hand). This stays right
    even when MediaPipe gives both hands the same label. With one hand, use
    MediaPipe's label, which comes out reversed for our mirrored frame.
    """
    found = result.hand_landmarks
    if len(found) >= 2:
        two = sorted(found[:2], key=lambda lm: lm[9].x)
        return [("Left", two[0]), ("Right", two[1])]
    out = []
    for lm, handed in zip(found, result.handedness):
        side = {"Left": "Right", "Right": "Left"}.get(handed[0].category_name)
        if side:
            out.append((side, lm))
    return out


# --- Fist calibration ---------------------------------------------------------------
def load_calibration():
    """Each hand's {"fist": ..., "open": ...} openness from CALIBRATION_FILE,
    or DEFAULT_CALIBRATION for a hand that hasn't been calibrated."""
    cal = {side: dict(DEFAULT_CALIBRATION) for side in ("Left", "Right")}
    try:
        saved = json.loads(CALIBRATION_FILE.read_text())
    except (OSError, ValueError):  # no file yet, or it's unreadable
        return cal
    for side in cal:
        s = saved.get(side, {})
        try:
            fist, opened = float(s["fist"]), float(s["open"])
        except (KeyError, TypeError, ValueError):
            continue
        if opened > fist:  # ignore nonsense, e.g. a hand-edited file
            cal[side] = {"fist": fist, "open": opened}
    return cal


def save_calibration(hands):
    """Write every hand's calibration to CALIBRATION_FILE."""
    data = {side: state.calibration for side, state in hands.items()}
    CALIBRATION_FILE.write_text(json.dumps(data, indent=2))


def finish_calibration(hands, samples):
    """Turn the recorded openness samples into each hand's new calibration.

    samples is {side: {"open": [...], "fist": [...]}}. A hand is only updated if it
    was seen in both steps and its fist clearly reads lower than its open hand.
    Returns a short message saying what happened.
    """
    done, failed = [], []
    for side, s in samples.items():
        if len(s["open"]) < 5 or len(s["fist"]) < 5:
            continue  # this hand wasn't in view long enough; keep its old calibration
        opened, fist = statistics.median(s["open"]), statistics.median(s["fist"])
        if opened - fist < 0.2:  # too close together to tell apart reliably
            failed.append(side)
            continue
        hands[side].calibration = {"fist": round(fist, 3), "open": round(opened, 3)}
        done.append(side)
    if done:
        try:
            save_calibration(hands)
        except OSError as e:
            print(f"Couldn't save the calibration: {e}")
    if failed:
        return f"Calibration failed ({' + '.join(failed)}): too similar, c to retry"
    if done:
        return f"Calibrated {' + '.join(done)} hand"
    return "Calibration failed: no hands seen, c to retry"


# --- On-screen panels --------------------------------------------------------------
# Top left: the keys and what they do. Top right: status and each hand's gesture
# levels. Styled like a HUD: dark see-through panels with a thin outline,
# segmented level bars and keycap-style keys.
KEY_HELP = [
    ("3 4 5", "map left pinch / fist / twist"),
    ("7 8 9", "map right pinch / fist / twist"),
    ("0", "stop mapping"),
    ("c", "calibrate fist"),
    ("space", "pause MIDI"),
    ("drag", "move pad / corner resizes"),
    ("r-click", "delete pad"),
    ("q", "quit"),
]

FONT_NAMES = ["menlo", "dejavusansmono", "consolas"]  # the first one installed is used
PANEL_OPACITY = 0.78  # how much navy covers the video behind a panel (0-1)
GESTURE_PANEL_W = 350  # widths in pixels
KEYS_PANEL_W = 320
ROW_H = 22             # height of one text row in pixels
KEYS_PANEL_H = 45 + ROW_H * (len(KEY_HELP) - 1) + 12
ADD_BUTTON = (10, 10 + KEYS_PANEL_H + 8, 150, 10 + KEYS_PANEL_H + 40)  # x0, y0, x1, y1 of "+ ADD PAD"


# --- Sharp drawing -----------------------------------------------------------------
# The window is usually smaller than the camera frame (it's shrunk to fit the
# screen). Drawing the panels on the full frame and then shrinking the whole
# picture smeared thin text and lines, so instead the camera image is resized to
# the window first and everything is drawn over it at the window's own pixels.
#
# Layout numbers stay in frame pixels, the same units the mouse and pads use.
# Every drawing function takes s, window pixels per frame pixel, to convert them.
#
# Text is drawn with a real font through pygame (FreeType), not OpenCV's
# putText, whose Hershey fonts are made of straight strokes and look rough at
# small sizes.
_fonts = {}       # (pixel size, bold) -> pygame Font
_text_masks = {}  # (text, pixel size, bold) -> the rendered text's coverage, 0-1


def sc(v, s):
    """A frame-pixel length or position in window pixels."""
    return round(v * s)


def frame_size(frame, s):
    """Width and height of a window-sized picture in frame pixels."""
    h, w = frame.shape[:2]
    return round(w / s), round(h / s)


def get_font(px, bold=False):
    """The UI font at px pixels, loaded once per size."""
    key = (px, bold)
    if key not in _fonts:
        pygame.font.init()
        path = next((p for p in map(pygame.font.match_font, FONT_NAMES) if p), None)
        font = pygame.font.Font(path, px)  # path None = pygame's built-in font
        font.set_bold(bold)
        _fonts[key] = font
    return _fonts[key]


def text_width(text, size, s, bold=False):
    """How wide text is at font size size, in frame pixels."""
    return get_font(max(1, sc(size, s)), bold).size(text)[0] / s


def put_text(frame, text, x, y, size, color, s, bold=False):
    """Draw text with the left end of its baseline at (x, y), like cv2.putText.
    size is the font size in frame pixels. Each text is rendered once, then its
    shape is reused and only blended in, so redrawing every frame stays cheap."""
    px = max(1, sc(size, s))
    font = get_font(px, bold)
    key = (text, px, bold)
    mask = _text_masks.get(key)
    if mask is None:
        if len(_text_masks) > 500:  # e.g. a countdown makes new texts; don't grow forever
            _text_masks.clear()
        rendered = font.render(text, True, (255, 255, 255))  # smooth edges, see-through background
        mask = (pygame.surfarray.array_alpha(rendered).T[..., None] / 255).astype(np.float32)
        _text_masks[key] = mask
    h, w = frame.shape[:2]
    tx, ty = sc(x, s), sc(y, s) - font.get_ascent()  # top-left of the text
    x0, y0 = max(0, tx), max(0, ty)
    x1, y1 = min(w, tx + mask.shape[1]), min(h, ty + mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = mask[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(roi.dtype)


def put_fitted(frame, text, x, y, size, color, max_w, s):
    """put_text, shrunk if needed so the text is no wider than max_w pixels."""
    tw = text_width(text, size, s)
    if tw > max_w:
        size *= max_w / tw
    put_text(frame, text, x, y, size, color, s)


def draw_rect(frame, x0, y0, x1, y1, color, s, fill=False):
    """Rectangle with corners in frame pixels: a 1-pixel outline, or filled."""
    cv2.rectangle(frame, (sc(x0, s), sc(y0, s)), (sc(x1, s), sc(y1, s)), color, -1 if fill else 1)


def draw_panel(frame, x0, y0, pw, ph, s, title=None, opacity=PANEL_OPACITY):
    """Dark see-through box with a thin outline and an optional small title
    with a divider line under it. opacity 1 makes it solid."""
    h, w = frame.shape[:2]
    X0, Y0 = max(0, sc(x0, s)), max(0, sc(y0, s))  # capitals: window pixels
    X1, Y1 = min(w, sc(x0 + pw, s)), min(h, sc(y0 + ph, s))
    roi = frame[Y0:Y1, X0:X1]
    # Tint the video behind the panel navy, so text reads on any background
    roi[:] = (roi * (1 - opacity) + np.array(NAVY) * opacity).astype(roi.dtype)
    cv2.rectangle(frame, (X0, Y0), (X1 - 1, Y1 - 1), NAVY_LINE, 1)
    if title:
        put_text(frame, title, x0 + 12, y0 + 18, 12, ORANGE, s)
        cv2.line(frame, (X0 + sc(12, s), sc(y0 + 25, s)), (X1 - sc(12, s), sc(y0 + 25, s)), NAVY_LINE, 1)


def draw_bar(frame, x, y, value, color, s, segments=10):
    """Segmented level bar for a MIDI value 0-127, bottom edge at y. Returns its
    width in frame pixels. Segment sizes are rounded once, so they all match."""
    seg_w, gap, seg_h = max(1, sc(5, s)), max(1, sc(2, s)), sc(10, s)
    lit = round(value / 127 * segments)
    X, Y = sc(x, s), sc(y, s)
    for i in range(segments):
        sx = X + i * (seg_w + gap)
        cv2.rectangle(frame, (sx, Y - seg_h), (sx + seg_w - 1, Y), color if i < lit else NAVY_UNLIT, -1)
    return (segments * (seg_w + gap) - gap) / s


def draw_hud(frame, values, solo, frozen, s, solo_left=0, message=None):
    """Top-right panel: a status line, then one row per hand with segmented
    bars for pinch and twist and a fist indicator.

    values is each hand's MIDI values, {side: {"pinch": 0-127, ...}}.
    solo is the soloed (side, gesture) or None; solo_left is seconds until it ends.
    message, if given, replaces the status line (used for calibration).
    """
    w = frame_size(frame, s)[0]
    x0, y0 = w - GESTURE_PANEL_W - 10, 10
    draw_panel(frame, x0, y0, GESTURE_PANEL_W, 45 + ROW_H * 2 + 12, s, "HAND MIDI // GESTURES")
    tx = x0 + 12
    y = y0 + 45

    # Status: a dot and text, green when live, orange when paused, mapping or showing a message
    if message:
        status, color = message, ORANGE
    elif frozen:
        status, color = "MIDI PAUSED", ORANGE
    elif solo:
        side, ctrl = solo
        status, color = f"MAPPING {side.upper()} {ctrl.upper()}  CC{CCS[side][ctrl]}  {solo_left:.0f}s", ORANGE
    else:
        status, color = "MIDI LIVE", GREEN
    cv2.circle(frame, (sc(tx + 4, s), sc(y - 4, s)), max(2, sc(4, s)), color, -1, cv2.LINE_AA)
    put_fitted(frame, status, tx + 14, y, 13, color, GESTURE_PANEL_W - 38, s)

    # One row per hand: bars for pinch and twist, then a box that lights up for a fist.
    # The gesture being mapped is labelled in orange.
    for side in ("Left", "Right"):
        y += ROW_H
        hand_color = HAND_COLORS[side]
        vals = values[side]
        put_text(frame, side[0], tx, y, 15, hand_color, s, bold=True)
        x = tx + 22
        for ctrl in ("pinch", "twist"):
            label_color = ORANGE if solo == (side, ctrl) else TEXT_DIM
            put_text(frame, ctrl.upper(), x, y, 11, label_color, s)
            x += 40
            x += draw_bar(frame, x, y, vals[ctrl], hand_color, s) + 12
        closed = vals["fist"] == 0
        draw_rect(frame, x, y - 10, x + 10, y, hand_color if closed else NAVY_LINE, s, fill=closed)
        fist_color = ORANGE if solo == (side, "fist") else (TEXT if closed else TEXT_DIM)
        put_text(frame, "FIST", x + 16, y, 11, fist_color, s)


def draw_keys(frame, s):
    """Top-left panel: each key drawn as a small keycap, with what it does."""
    x0, y0 = 10, 10
    draw_panel(frame, x0, y0, KEYS_PANEL_W, KEYS_PANEL_H, s, "CONTROLS")
    tx = x0 + 12
    y = y0 + 45
    for key, action in KEY_HELP:
        kw = text_width(key, 11, s)
        draw_rect(frame, tx, y - 13, tx + kw + 10, y + 4, NAVY_LINE, s)
        put_text(frame, key, tx + 5, y, 11, ORANGE, s)
        put_text(frame, action, tx + 66, y, 12, TEXT_DIM, s)
        y += ROW_H


def draw_prompt(frame, text, s):
    """Draw a large instruction across the middle of the frame (used during calibration)."""
    w, h = frame_size(frame, s)
    size = 30
    size = min(size, size * (w - 60) / text_width(text, size, s, bold=True))  # shrink to fit
    tw, th = text_width(text, size, s, bold=True), size * 0.73  # th: capital letter height
    x, y = (w - tw) / 2, h / 2
    draw_panel(frame, x - 24, y - th - 22, tw + 48, th + 44, s)
    put_text(frame, text, x, y, size, ORANGE, s, bold=True)


# --- Hand sketch -------------------------------------------------------------------
# The hand is drawn like a quick pencil sketch: each bone is two loose strokes
# that overshoot the joints a little, sit slightly off-centre and bow slightly.
# Every wobble is a fraction of the hand's size, so it looks the same near or far.
SKETCH_STROKES = 2        # strokes per bone
SKETCH_OVERSHOOT = 0.06   # max overshoot past each joint, as a fraction of hand size
SKETCH_OFFSET = 0.02      # max sideways shift of a stroke's ends
SKETCH_BEND = 0.025       # max bow in the middle of a stroke
SKETCH_VARIANTS = 3       # sets of wobbles to cycle through...
SKETCH_BOIL_SECONDS = 0.25  # ...one every this many seconds, so the lines gently "boil"
                            # like hand-drawn animation (0 = keep one still set)


def _make_sketch_wobbles(seed=7):
    """Pre-pick every stroke's wobble: [variant][bone][stroke] = (overshoot at start,
    overshoot at end, sideways shift at start, at end, bow). Picked once with a fixed
    seed, so the strokes hold their shape instead of flickering every frame."""
    rng = random.Random(seed)
    return [[[(rng.uniform(0, SKETCH_OVERSHOOT), rng.uniform(0, SKETCH_OVERSHOOT),
               rng.uniform(-SKETCH_OFFSET, SKETCH_OFFSET), rng.uniform(-SKETCH_OFFSET, SKETCH_OFFSET),
               rng.uniform(-SKETCH_BEND, SKETCH_BEND))
              for _ in range(SKETCH_STROKES)]
             for _ in HAND_CONNECTIONS]
            for _ in range(SKETCH_VARIANTS)]


SKETCH_WOBBLES = _make_sketch_wobbles()


def lighten(color, amount):
    """Mix a BGR colour toward white by amount (0 = unchanged, 1 = white)."""
    return tuple(int(c + (255 - c) * amount) for c in color)


def sketch_stroke(frame, p, q, wobble, size, color, thick):
    """One loose pencil stroke from p to q, shaped by wobble (see _make_sketch_wobbles)."""
    over0, over1, off0, off1, bend = wobble
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length  # unit vector at right angles to the bone
    start, end = -over0 * size / length, 1 + over1 * size / length  # with the overshoot
    points = []
    for i in range(7):  # 7 points along the stroke are enough for a smooth bow
        t = i / 6
        along = start + (end - start) * t
        side = (off0 + (off1 - off0) * t + bend * math.sin(math.pi * t)) * size
        points.append((p[0] + dx * along + nx * side, p[1] + dy * along + ny * side))
    cv2.polylines(frame, [np.array(points, np.int32)], False, color, thick, cv2.LINE_AA)


def dashed_line(frame, p, q, color, dash=8, gap=6):
    """Straight dashed line from p to q (all in window pixels)."""
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    d = 0.0
    while d < length:
        a, b = d / length, min(d + dash, length) / length
        cv2.line(frame,
                 (int(p[0] + (q[0] - p[0]) * a), int(p[1] + (q[1] - p[1]) * a)),
                 (int(p[0] + (q[0] - p[0]) * b), int(p[1] + (q[1] - p[1]) * b)),
                 color, 1, cv2.LINE_AA)
        d += dash + gap


def draw_sketch_hand(frame, pts, color, fist_closed, s):
    """Draw one hand as a sketch. pts are the 21 landmarks in frame pixels (floats)."""
    pts = [(x * s, y * s) for x, y in pts]  # to window pixels
    size = math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]) or 1.0  # hand size
    variant = int(time.time() / SKETCH_BOIL_SECONDS) % SKETCH_VARIANTS if SKETCH_BOIL_SECONDS else 0
    soft = lighten(color, 0.45)  # paler colour for the second, lighter stroke
    firm = max(1, sc(2, s))      # thickness of the firm strokes

    # Bones: a firm stroke, then a lighter one over it
    for bone, (a, b) in enumerate(HAND_CONNECTIONS):
        for i, wobble in enumerate(SKETCH_WOBBLES[variant][bone]):
            sketch_stroke(frame, pts[a], pts[b], wobble, size,
                          color if i == 0 else soft, firm if i == 0 else 1)

    # Joints: small rings, a little bigger at the fingertips
    for i, (x, y) in enumerate(pts):
        r = max(2, int(size * (0.04 if i in (4, 8, 12, 16, 20) else 0.025)))
        cv2.circle(frame, (int(x), int(y)), r, soft, 1, cv2.LINE_AA)

    # Pinch: a dashed line across the thumb-index gap
    dashed_line(frame, pts[4], pts[8], color, dash=8 * s, gap=6 * s)

    # Knuckle ring: drawn twice slightly apart like a quick doodle, filled for a fist
    cx, cy = int(pts[9][0]), int(pts[9][1])
    r = max(4, int(size * 0.07))
    if fist_closed:
        cv2.circle(frame, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r, color, firm, cv2.LINE_AA)
    cv2.circle(frame, (cx + sc(2, s), cy - sc(1, s)), r + sc(2, s), soft, 1, cv2.LINE_AA)


# --- Note pads ---------------------------------------------------------------------
# Red boxes you place with the mouse. Poking one with either index fingertip
# sends a note-on (velocity PAD_VELOCITY); taking it out sends the note-off.
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(note):
    """MIDI note number as Ableton names it, e.g. 36 -> "C1"."""
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 2}"


class Pad:
    """One note pad: a box on screen and the note it plays.

    Its position and size are fractions of the frame (0-1), so the layout
    stays put if the camera resolution changes.
    """

    def __init__(self, x, y, w, h, note):
        self.x, self.y, self.w, self.h = x, y, w, h  # top-left corner and size
        self.note = note              # MIDI note number it plays
        self.holders = set()          # sides whose fingertip is in the pad right now
        self.sounding = False         # True between its note-on and note-off
        self.hit_side = None          # hand that hit it last, for its colour
        self.last_hit = float("-inf") # time of the last hit, for the cooldown

    def rect(self, w, h, grow=0.0):
        """The pad in pixels as (x0, y0, x1, y1), grown on every side by grow
        times its smaller side (a negative grow shrinks it)."""
        x0, y0, x1, y1 = self.x * w, self.y * h, (self.x + self.w) * w, (self.y + self.h) * h
        m = grow * min(x1 - x0, y1 - y0)
        return x0 - m, y0 - m, x1 + m, y1 + m

    def contains(self, p, w, h, grow=0.0):
        """Is point p (pixels) inside the pad, grown or shrunk by grow?"""
        x0, y0, x1, y1 = self.rect(w, h, grow)
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1

    def crossed(self, p, q, w, h):
        """Did the straight path from p to q pass clearly inside the pad?
        Catches a fast poke that jumps right over the pad between two frames."""
        steps = max(1, math.ceil(math.hypot(q[0] - p[0], q[1] - p[1]) / 5))  # a check every 5 px
        return any(self.contains((p[0] + (q[0] - p[0]) * i / steps,
                                  p[1] + (q[1] - p[1]) * i / steps), w, h, -PAD_EDGE)
                   for i in range(steps + 1))

    def note_on(self, port, velocity, side, t):
        """Play the pad's note. If it's already sounding (the other hand is in
        it), end that note first so the new hit plays again."""
        if self.sounding:
            self.note_off(port)
        port.send(mido.Message("note_on", channel=MIDI_CHANNEL, note=self.note, velocity=velocity))
        self.sounding, self.hit_side, self.last_hit = True, side, t

    def note_off(self, port):
        """End the pad's note."""
        port.send(mido.Message("note_off", channel=MIDI_CHANNEL, note=self.note, velocity=0))
        self.sounding = False


def load_pads():
    """Pads saved in PADS_FILE, or none if there's no file yet."""
    try:
        saved = json.loads(PADS_FILE.read_text())
    except (OSError, ValueError):
        return []
    pads = []
    for p in saved if isinstance(saved, list) else []:
        try:
            pads.append(Pad(float(p["x"]), float(p["y"]), float(p["w"]), float(p["h"]),
                            int(p["note"]) & 127))
        except (KeyError, TypeError, ValueError):
            continue  # skip a broken entry, e.g. from hand-editing the file
    return pads


def save_pads(pads):
    """Write the pad layout to PADS_FILE."""
    data = [{"x": round(p.x, 4), "y": round(p.y, 4), "w": round(p.w, 4), "h": round(p.h, 4),
             "note": p.note} for p in pads]
    try:
        PADS_FILE.write_text(json.dumps(data, indent=2))
    except OSError as e:
        print(f"Couldn't save the pads: {e}")


def play_pads(pads, tips, prev_tips, t, w, h, port):
    """Hit and release the pads with this frame's index fingertips.

    tips is {side: (x, y)} in pixels for each visible hand, and prev_tips the
    same from the last frame (to catch a poke that skips over a pad).
    """
    for pad in pads:
        for side in ("Left", "Right"):
            tip = tips.get(side)
            prev = prev_tips.get(side)
            was_in = side in pad.holders
            if tip is None:        # hand out of view: let go
                now_in = False
            elif was_in:           # already in: stays in until clearly outside
                now_in = pad.contains(tip, w, h, PAD_EDGE)
            else:                  # coming in: clearly inside, or passed right through it
                now_in = (pad.contains(tip, w, h, -PAD_EDGE)
                          or (prev is not None and pad.crossed(prev, tip, w, h)))

            if now_in and not was_in:
                pad.holders.add(side)
                if t - pad.last_hit >= PAD_COOLDOWN:
                    pad.note_on(port, PAD_VELOCITY, side, t)
            elif was_in and not now_in:
                pad.holders.discard(side)

        # Note-off once no fingertip is left in the pad. A poke that passed
        # right through is released here on the next frame, since by then
        # the fingertip is clearly outside.
        if pad.sounding and not pad.holders:
            pad.note_off(port)


def silence_pads(pads, port):
    """End every sounding note and forget which fingertips were in the pads
    (used while MIDI is paused, mapping or calibrating, and on quit)."""
    for pad in pads:
        if pad.sounding:
            pad.note_off(port)
        pad.holders.clear()


class PadEditor:
    """Mouse editing of the pads: click "+ ADD PAD" for a new one, drag a pad to
    move it, drag its bottom-right corner to resize it, right-click to delete it.
    Every change is saved straight away.

    The window thread calls press / motion / release with mouse positions in
    frame pixels. The MIDI thread plays the pads at the same time, so every
    change is made holding lock.
    """

    def __init__(self, pads, port, lock):
        self.pads = pads
        self.port = port      # to end a deleted pad's note
        self.lock = lock      # shared with the MIDI thread
        self.size = (1, 1)    # frame width and height in pixels, set every frame
        self.drag = None      # while dragging: (pad, "move" or "resize", grab offset x, y)
        self.picking = False  # True while the note picker is open
        self.mouse = (0, 0)   # last mouse position, for the picker's highlight
        self.changed = False  # True = the window needs redrawing

    def pad_at(self, x, y):
        """The topmost pad under the mouse and which part: "corner" or "body"."""
        w, h = self.size
        for pad in reversed(self.pads):  # drawn last = on top
            x0, y0, x1, y1 = pad.rect(w, h)
            if x0 <= x <= x1 and y0 <= y <= y1:
                return pad, "corner" if x >= x1 - HANDLE_PX and y >= y1 - HANDLE_PX else "body"
        return None, None

    def add(self, note):
        """New square pad near the middle, playing note."""
        w, h = self.size
        ph = PAD_SIZE
        pw = PAD_SIZE * h / w                    # same number of pixels as the height
        nudge = 0.03 * (len(self.pads) % 6)      # step new pads apart so they don't stack exactly
        self.pads.append(Pad(0.5 - pw / 2 + nudge, 0.5 - ph / 2 + nudge, pw, ph, note))
        save_pads(self.pads)

    def press(self, x, y, button):
        """A mouse button went down at (x, y). button: 1 = left, 3 = right."""
        with self.lock:
            self.changed = True
            if self.picking:  # the note picker is open: pick a note, or close it
                panel, cells = note_picker_layout(*self.size)
                px0, py0, px1, py1 = panel
                inside = px0 <= x <= px1 and py0 <= y <= py1
                if button == 1 and inside:
                    for note, (cx0, cy0, cx1, cy1) in cells:
                        if cx0 <= x <= cx1 and cy0 <= y <= cy1:
                            self.add(note)
                            self.picking = False
                    return    # a click between notes does nothing
                self.picking = False  # a click outside the picker (or a right-click) closes it
                return
            if button == 1:
                bx0, by0, bx1, by1 = ADD_BUTTON
                if bx0 <= x <= bx1 and by0 <= y <= by1:
                    self.picking = True  # choose the note first; the pad is made on click
                    return
                pad, part = self.pad_at(x, y)
                if pad:
                    self.pads.remove(pad)    # bring it to the top while it's moved
                    self.pads.append(pad)
                    x0, y0, x1, y1 = pad.rect(*self.size)
                    if part == "corner":     # remember where in the corner it was grabbed
                        self.drag = (pad, "resize", x1 - x, y1 - y)
                    else:                    # remember where in the pad it was grabbed
                        self.drag = (pad, "move", x - x0, y - y0)
            elif button == 3:
                pad, _ = self.pad_at(x, y)
                if pad:
                    if pad.sounding:
                        pad.note_off(self.port)  # don't leave its note stuck on
                    self.pads.remove(pad)
                    save_pads(self.pads)

    def motion(self, x, y):
        """The mouse moved to (x, y): move or resize the pad being dragged, or
        move the note picker's highlight."""
        self.mouse = (x, y)
        if self.picking:
            self.changed = True
        if not self.drag:
            return
        with self.lock:
            w, h = self.size
            pad, mode, ox, oy = self.drag
            if mode == "move":           # keep the whole pad on screen
                pad.x = min(max(0.0, (x - ox) / w), 1 - pad.w)
                pad.y = min(max(0.0, (y - oy) / h), 1 - pad.h)
            else:                        # the corner follows the mouse, within limits
                pad.w = min(max(PAD_MIN_SIZE * h / w, (x + ox) / w - pad.x), 1 - pad.x)
                pad.h = min(max(PAD_MIN_SIZE, (y + oy) / h - pad.y), 1 - pad.y)
            self.changed = True

    def release(self):
        """The left button came up: finish the drag and save."""
        if self.drag:
            with self.lock:
                self.drag = None
                save_pads(self.pads)


def draw_pads(frame, pads, s):
    """Each pad as a see-through red box with its note name and a resize corner.
    While it's sounding it fills with the colour of the hand that hit it."""
    h, w = frame.shape[:2]
    fw, fh = frame_size(frame, s)
    for pad in pads:
        px0, py0 = pad.rect(fw, fh)[:2]  # frame pixels, for the label
        x0, y0, x1, y1 = (sc(v, s) for v in pad.rect(fw, fh))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        if pad.sounding:
            fill, opacity = HAND_COLORS[pad.hit_side], 0.6
        else:
            fill, opacity = RED, 0.15
        roi = frame[y0:y1, x0:x1]
        roi[:] = (roi * (1 - opacity) + np.array(fill) * opacity).astype(roi.dtype)
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), RED, max(1, sc(2, s)), cv2.LINE_AA)

        put_text(frame, note_name(pad.note), px0 + 8, py0 + 20, 15, TEXT, s)

        # Resize corner: a small filled triangle
        hp = sc(HANDLE_PX, s)
        corner = np.array([(x1 - 1, y1 - 1 - hp), (x1 - 1, y1 - 1), (x1 - 1 - hp, y1 - 1)], np.int32)
        cv2.fillConvexPoly(frame, corner, RED, cv2.LINE_AA)


PICKER_CELL_W, PICKER_CELL_H, PICKER_GAP = 56, 36, 4  # note picker cell size and spacing, pixels
PICKER_LABEL_W = 34   # room on the left of each row for its octave number


def note_picker_layout(w, h):
    """Where the note picker sits in a w x h frame: (panel rect, [(note, cell rect), ...]).
    One row per octave, C to B like a keyboard, from NOTE_PICKER_LOW to NOTE_PICKER_HIGH.
    Used for both drawing and clicking, so they always agree."""
    first_octave, last_octave = NOTE_PICKER_LOW // 12, NOTE_PICKER_HIGH // 12
    rows = last_octave - first_octave + 1
    pw = 12 + PICKER_LABEL_W + 12 * (PICKER_CELL_W + PICKER_GAP) + 8
    ph = 45 + rows * (PICKER_CELL_H + PICKER_GAP) + 8
    x0, y0 = (w - pw) // 2, (h - ph) // 2
    cells = []
    for note in range(NOTE_PICKER_LOW, NOTE_PICKER_HIGH + 1):
        row, col = note // 12 - first_octave, note % 12
        cx = x0 + 12 + PICKER_LABEL_W + col * (PICKER_CELL_W + PICKER_GAP)
        cy = y0 + 45 + row * (PICKER_CELL_H + PICKER_GAP)
        cells.append((note, (cx, cy, cx + PICKER_CELL_W, cy + PICKER_CELL_H)))
    return (x0, y0, x0 + pw, y0 + ph), cells


def draw_note_picker(frame, used, mouse, s):
    """The note picker: a panel of note cells. Sharps are darker, like black keys;
    notes already on a pad get a small red dot; the cell under the mouse is lit."""
    (x0, y0, x1, y1), cells = note_picker_layout(*frame_size(frame, s))
    draw_panel(frame, x0, y0, x1 - x0, y1 - y0, s, "PICK A NOTE FOR THE NEW PAD   //   ESC TO CANCEL",
               opacity=1.0)  # solid, so pads behind it don't show through
    mx, my = mouse
    for note, (cx0, cy0, cx1, cy1) in cells:
        sharp = "#" in NOTE_NAMES[note % 12]
        if note % 12 == 0:  # octave number at the start of each row
            put_text(frame, str(note // 12 - 2), x0 + 16, cy0 + 23, 14, TEXT_DIM, s)
        hover = cx0 <= mx <= cx1 and cy0 <= my <= cy1
        if hover:
            draw_rect(frame, cx0, cy0, cx1, cy1, RED, s, fill=True)
        elif sharp:
            draw_rect(frame, cx0, cy0, cx1, cy1, NAVY_UNLIT, s, fill=True)
        draw_rect(frame, cx0, cy0, cx1, cy1, RED if hover else NAVY_LINE, s)
        label = note_name(note)
        tw = text_width(label, 13, s)
        color = TEXT if hover or not sharp else TEXT_DIM
        put_text(frame, label, cx0 + (PICKER_CELL_W - tw) / 2, cy0 + 23, 13, color, s)
        if note in used:
            cv2.circle(frame, (sc(cx1 - 7, s), sc(cy0 + 7, s)), max(2, sc(3, s)),
                       TEXT if hover else RED, -1, cv2.LINE_AA)


def draw_add_button(frame, s):
    """The "+ ADD PAD" button under the keys panel."""
    x0, y0, x1, y1 = ADD_BUTTON
    draw_panel(frame, x0, y0, x1 - x0, y1 - y0, s)
    put_text(frame, "+ ADD PAD", x0 + 14, y0 + 21, 14, RED, s)


# --- Latency timing ----------------------------------------------------------------
def stage_times(t0, t1, t2, t3, t4):
    """This frame's time per stage in ms, from the time.perf_counter() marks in
    run_pipeline(). Drawing isn't here: it happens in the window thread."""
    return {
        "camera":     (t1 - t0) * 1000,  # waiting for the camera frame
        "detect":     (t2 - t1) * 1000,  # MediaPipe hand detection
        "gesture":    (t3 - t2) * 1000,  # gesture maths
        "midi":       (t4 - t3) * 1000,  # sending MIDI (gestures and pads)
        "processing": (t4 - t1) * 1000,  # frame received -> MIDI sent
        "loop":       (t4 - t0) * 1000,  # whole frame, start to end
    }


# --- Latency log -------------------------------------------------------------------
# Every run saves each frame's stage times to latency_logs/runs/run_<date>_<time>.csv,
# then adds one row of statistics to latency_logs/summary.csv and rewrites
# latency_logs/summary.md, a table of every run (open it with Markdown preview).
LOG_DIR = Path("latency_logs")
WARMUP_FRAMES = 30  # skip the first ~1 s (model and camera settling) in the statistics
TIME_KEYS = ["camera", "detect", "gesture", "midi", "processing", "loop"]
SUMMARY_COLUMNS = [
    "run", "duration_s", "frames", "fps",
    "processing_median_ms", "processing_p95_ms", "processing_max_ms",
    "processing_0_hands_ms", "processing_1_hand_ms", "processing_2_hands_ms",
    "camera_median_ms", "detect_median_ms", "gesture_median_ms",
    "midi_median_ms", "draw_median_ms", "loop_median_ms",
]


def percentile(values, pct):
    """Value below which pct% of the values fall (nearest-rank method)."""
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(pct / 100 * len(s)) - 1))]


def save_latency_log(rows, run_name):
    """Write this run's per-frame CSV, then add its statistics to the summary table."""
    if not rows:
        return
    runs_dir = LOG_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw per-frame times for this run
    with open(runs_dir / f"run_{run_name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "time_s", "hands"] + TIME_KEYS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    # 2. Statistics (after warm-up; fall back to all frames for very short runs)
    used = rows[WARMUP_FRAMES:] or rows

    def med(key, subset=used):
        vals = [r[key] for r in subset]
        return round(statistics.median(vals), 2) if vals else ""

    def med_hands(n):
        return med("processing", [r for r in used if r["hands"] == n])

    loop_med = statistics.median(r["loop"] for r in used)
    processing = [r["processing"] for r in used]
    summary = {
        "run": run_name,
        "duration_s": round(rows[-1]["time_s"], 1),
        "frames": len(rows),
        "fps": round(1000 / loop_med, 1) if loop_med > 0 else "",
        "processing_median_ms": med("processing"),
        "processing_p95_ms": round(percentile(processing, 95), 2),
        "processing_max_ms": round(max(processing), 2),
        "processing_0_hands_ms": med_hands(0),
        "processing_1_hand_ms": med_hands(1),
        "processing_2_hands_ms": med_hands(2),
        **{f"{k}_median_ms": med(k) for k in ["camera", "detect", "gesture", "midi", "loop"]},
        "draw_median_ms": "",  # drawing now runs in its own thread, off the MIDI path
    }

    # 3. Add it to summary.csv (one row per run)
    summary_csv = LOG_DIR / "summary.csv"
    new_file = not summary_csv.exists()
    with open(summary_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(summary)

    # 4. Rewrite summary.md as a readable table of every run so far
    with open(summary_csv, newline="") as f:
        all_runs = list(csv.DictReader(f))
    headings = ["Run", "Length (s)", "FPS", "Frame→MIDI median", "p95", "max",
                "0 hands", "1 hand", "2 hands", "Camera wait", "Detection", "Gesture",
                "MIDI", "Draw"]
    keys = ["run", "duration_s", "fps", "processing_median_ms", "processing_p95_ms",
            "processing_max_ms", "processing_0_hands_ms", "processing_1_hand_ms",
            "processing_2_hands_ms", "camera_median_ms", "detect_median_ms",
            "gesture_median_ms", "midi_median_ms", "draw_median_ms"]
    lines = [
        "# Latency log",
        "",
        "One row per run. Times are in milliseconds (medians unless marked p95/max), "
        f"skipping the first {WARMUP_FRAMES} frames of each run.",
        "\"Frame→MIDI\" is the time from a camera frame arriving to its MIDI being sent "
        "(your code only; the camera's own delay is not included). "
        "\"0/1/2 hands\" is the Frame→MIDI median with that many hands visible.",
        "",
        "| " + " | ".join(headings) + " |",
        "|" + "---|" * len(headings),
    ]
    for r in all_runs:
        lines.append("| " + " | ".join(str(r.get(k, "")) or "–" for k in keys) + " |")
    (LOG_DIR / "summary.md").write_text("\n".join(lines) + "\n")

    print(f"Latency log saved: {runs_dir / f'run_{run_name}.csv'} "
          f"(frame→MIDI median {summary['processing_median_ms']} ms, {summary['fps']} fps)")



# --- Two threads ---------------------------------------------------------------------
# The program runs as two threads, so the window can never slow the MIDI down:
#   MIDI thread (run_pipeline): camera -> hands -> gestures -> MIDI, as fast as frames arrive.
#   Window thread (main):        mouse, keys and drawing, in a pygame window.
# The window is pygame rather than OpenCV's own (cv2.imshow) because on macOS
# OpenCV handles only one mouse or key event per cv2.waitKey() call, ~11 ms each,
# so while dragging a pad the trackpad's events queued up and the pad lagged.
# pygame hands over every waiting event at once and shows a frame in ~3 ms.
# Anything both threads use is only touched while holding Shared.lock.

class Shared:
    """State shared by the two threads. Hold lock while reading or changing it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()  # set when either thread wants to quit
        self.frozen = False      # True = send no MIDI at all
        self.solo = None         # soloed (side, gesture), or None when everything sends
        self.solo_until = 0.0    # time when the solo switches itself off
        self.calib = None        # while calibrating: {"step": index into CALIBRATION_STEPS, "until": end time, "samples": ...}
        self.notice = None       # short message shown in the panel after calibrating
        self.notice_until = 0.0  # time when that message disappears
        self.last_sent = {}      # CC number -> last value sent, so only changes are sent
        self.view = None         # newest frame and what was found in it, for drawing


def run_pipeline(cap, landmarker, port, hands, pads, editor, sh, log_rows):
    """The MIDI thread: camera -> hands -> gestures -> MIDI for every frame.

    It never draws or waits for the window. Each frame it hands the window
    thread a "view" to draw: the frame, the hand points and the MIDI values.
    """
    start = time.time()
    last_ts = -1        # last timestamp given to MediaPipe (ms)
    prev_tips = {}      # side -> last frame's index fingertip (x, y), for the pads
    run_start = time.perf_counter()
    try:
        while not sh.stop.is_set():
            t0 = time.perf_counter()  # start of this frame

            # 1. Grab a frame and mirror it so the window behaves like a mirror
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            t1 = time.perf_counter()  # frame received

            # 2. Find the hands. MediaPipe wants RGB (OpenCV gives BGR) and a
            #    timestamp in ms that always goes up, even for two frames in the same ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int((time.time() - start) * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)
            t2 = time.perf_counter()  # hands found

            with sh.lock:
                editor.size = (w, h)

                # 3. Measure each hand, keeping its points for drawing and its
                #    index fingertip for the pads
                seen = set()
                hand_pts = {}  # side -> 21 landmarks in pixels
                tips = {}      # side -> index fingertip (x, y) in pixels
                for side, lm in assign_sides(result):
                    if side in seen:
                        continue
                    seen.add(side)
                    hands[side].update(lm, w, h, t1)  # t1 = when this frame arrived
                    pts = [(p.x * w, p.y * h) for p in lm]
                    hand_pts[side] = pts
                    tips[side] = pts[8]

                # 4. Hands not seen this frame keep their values but release the fist
                for side, state in hands.items():
                    if side not in seen:
                        state.lost()

                # End the solo once its time is up
                if sh.solo and time.time() >= sh.solo_until:
                    sh.solo = None

                # Calibration (key c): a get-ready countdown, then record each visible
                # hand's openness with hands open, then as fists. The first part of the
                # open and fist steps isn't recorded, so you have time to change pose.
                calib = sh.calib
                if calib:
                    now = time.time()
                    step = CALIBRATION_STEPS[calib["step"]][0]
                    if step != "ready" and now >= calib["until"] - CALIBRATION_SECONDS + CALIBRATION_SETTLE:
                        for side in seen:
                            calib["samples"][side][step].append(hands[side].openness)
                    if now >= calib["until"]:
                        if calib["step"] < len(CALIBRATION_STEPS) - 1:  # go to the next step
                            calib["step"] += 1
                            calib["until"] = now + CALIBRATION_SECONDS
                        else:
                            sh.notice = finish_calibration(hands, calib["samples"])
                            sh.notice_until = now + 4
                            print(sh.notice)
                            sh.calib = None

                t3 = time.perf_counter()  # gestures measured

                # 5. Send MIDI: while soloed, send only the soloed gesture, and only
                #    send values that changed. Nothing is sent while calibrating, so
                #    opening and closing your hands doesn't flip your effects.
                if not sh.frozen and not sh.calib:
                    for side, state in hands.items():
                        for ctrl, value in state.midi_values().items():
                            if sh.solo and sh.solo != (side, ctrl):
                                continue
                            cc = CCS[side][ctrl]
                            if sh.last_sent.get(cc) != value:
                                port.send(mido.Message("control_change", channel=MIDI_CHANNEL,
                                                       control=cc, value=value))
                                sh.last_sent[cc] = value

                # Pads: notes from the index fingertips. Silent while paused,
                # calibrating or mapping, so Ableton's MIDI Map can't grab a note
                if not sh.frozen and not sh.calib and not sh.solo:
                    play_pads(pads, tips, prev_tips, t1, w, h, port)
                else:
                    silence_pads(pads, port)
                prev_tips = tips

                t4 = time.perf_counter()  # MIDI sent

                # 6. Hand this frame to the window thread to draw
                sh.view = {"frame": frame, "hand_pts": hand_pts,
                           "values": {side: s.midi_values() for side, s in hands.items()}}

            log_rows.append({"frame": len(log_rows), "time_s": t4 - run_start,
                             "hands": len(seen), **stage_times(t0, t1, t2, t3, t4)})
    finally:
        sh.stop.set()  # if this thread stops (camera lost, an error), the window closes too


def draw_window(view, size, pads, picker, solo, frozen, solo_left, calib, message):
    """Draw one picture for the window, size = (width, height) in window pixels:
    the camera image resized to fit, the pads, the sketch hands over them, then
    the panels, any calibration prompt and the note picker if it's open
    (picker = (notes already used, mouse position), or None). The camera frame
    itself isn't changed, so it can be redrawn while a pad is dragged."""
    camera = view["frame"]
    s = size[0] / camera.shape[1]  # window pixels per frame pixel
    if s == 1.0:
        frame = camera.copy()
    else:  # INTER_AREA shrinks cleanly; INTER_LINEAR for a window bigger than the camera
        frame = cv2.resize(camera, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    draw_pads(frame, pads, s)
    for side, pts in view["hand_pts"].items():
        draw_sketch_hand(frame, pts, HAND_COLORS[side], view["values"][side]["fist"] == 0, s)
    if calib:
        step, until = calib
        secs = math.ceil(max(0.0, until - time.time()))
        draw_prompt(frame, f"{CALIBRATION_STEPS[step][1]}  {secs}", s)
    draw_keys(frame, s)
    draw_add_button(frame, s)
    draw_hud(frame, view["values"], solo, frozen, s, solo_left, message)
    if picker:
        draw_note_picker(frame, *picker, s)
    return frame


def handle_key(key, sh, hands, port):
    """React to a key press (q is handled in main). key is the key's character code."""
    with sh.lock:
        if key == ord(" "):
            sh.frozen = not sh.frozen
        elif key == ord("0"):
            sh.solo = None
        elif key == ord("c") and not sh.calib:
            sh.calib = {"step": 0, "until": time.time() + CALIBRATION_SECONDS,
                        "samples": {side: {"open": [], "fist": []} for side in hands}}
        elif key in LEARN_KEYS:
            sh.solo = LEARN_KEYS[key]
            sh.solo_until = time.time() + SOLO_SECONDS
            # Send it once right away so Ableton's MIDI Map has something to pick up
            side, ctrl = sh.solo
            cc = CCS[side][ctrl]
            value = hands[side].midi_values()[ctrl]
            port.send(mido.Message("control_change", channel=MIDI_CHANNEL,
                                   control=cc, value=value))
            sh.last_sent[cc] = value


def main():
    # Connect to MIDI first, so a missing IAC Driver stops us before the camera turns on
    port = open_midi_port()

    # VIDEO mode tracks hands from frame to frame instead of searching from scratch
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,  # how sure it must be to report a new hand
        min_hand_presence_confidence=0.6,   # how sure it must be the hand is still there
        min_tracking_confidence=0.5,        # how closely it must match the last frame's hand
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)  # first camera macOS lists
    if not cap.isOpened():
        raise SystemExit("Couldn't open the webcam. Check camera permissions.")

    sh = Shared()
    calibration = load_calibration()  # your saved fist calibration, or defaults
    hands = {side: HandState(calibration[side]) for side in ("Left", "Right")}
    pads = load_pads()
    editor = PadEditor(pads, port, sh.lock)
    log_rows = []       # every frame's stage times, saved to CSV when the program closes
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # The window is opened when the first frame arrives, since its size depends on the camera
    pygame.init()
    pygame.display.set_caption("Hand MIDI")
    screen = None       # the pygame window
    scale = 1.0         # window pixels per frame pixel (the window is shrunk to fit the screen)

    # Start the MIDI thread. daemon=True: it can't keep the program alive on its own
    worker = threading.Thread(target=run_pipeline, daemon=True,
                              args=(cap, landmarker, port, hands, pads, editor, sh, log_rows))
    worker.start()

    drawn = None        # the view last drawn, so each frame is drawn once
    redraw = False      # True = draw again even without a new frame (after a key press)
    try:
        while not sh.stop.is_set():
            # 1. Mouse and keyboard: pygame hands over every event since last time.
            #    Mouse positions are divided by scale to get frame pixels
            quit_now = False
            for event in pygame.event.get() if screen else []:
                if event.type == pygame.QUIT:  # the window's close button
                    quit_now = True
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    editor.press(event.pos[0] / scale, event.pos[1] / scale, event.button)
                elif event.type == pygame.MOUSEMOTION:
                    editor.motion(event.pos[0] / scale, event.pos[1] / scale)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    editor.release()
                elif event.type == pygame.KEYDOWN:
                    redraw = True
                    if event.key == pygame.K_q:
                        quit_now = True
                    elif event.key == pygame.K_ESCAPE:
                        editor.picking = False  # close the note picker
                    else:
                        handle_key(event.key, sh, hands, port)
            if quit_now:
                break

            # 2. Take what's needed for drawing while holding the lock, then draw
            #    without it, so the MIDI thread never waits for the drawing
            with sh.lock:
                view = sh.view
                draw_now = view is not None and (view is not drawn or redraw or editor.changed)
                if draw_now:
                    editor.changed = False
                    pads_now = [copy.copy(p) for p in pads]  # a snapshot of each pad
                    picker = ({p.note for p in pads}, editor.mouse) if editor.picking else None
                    now = time.time()
                    calib = (sh.calib["step"], sh.calib["until"]) if sh.calib else None
                    message = ("CALIBRATING fist (MIDI paused)" if calib
                               else sh.notice if now < sh.notice_until else None)
                    status = (sh.solo, sh.frozen, max(0.0, sh.solo_until - now), calib, message)
            if not draw_now:
                time.sleep(0.002)  # nothing new: rest briefly instead of spinning
                continue

            if screen is None:  # first frame: open a window that fits on the screen
                fh, fw = view["frame"].shape[:2]
                desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
                scale = min(1.0, desk_w * 0.95 / fw, (desk_h - 100) / fh)
                screen = pygame.display.set_mode((round(fw * scale), round(fh * scale)))
            frame = draw_window(view, screen.get_size(), pads_now, picker, *status)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # pygame wants RGB
            screen.blit(pygame.image.frombuffer(rgb.data, screen.get_size(), "RGB"), (0, 0))
            pygame.display.flip()
            drawn, redraw = view, False
    finally:
        # Stop the MIDI thread, then close everything, however the loop ended.
        # End any pad notes first, so none are left stuck on in Ableton
        sh.stop.set()
        worker.join(timeout=2)
        with sh.lock:
            silence_pads(pads, port)
        cap.release()
        pygame.quit()
        landmarker.close()
        port.close()
        # Save this run's latency log and update the summary table
        try:
            save_latency_log(log_rows, run_name)
        except OSError as e:
            print(f"Couldn't save the latency log: {e}")


# Run main() only when this file is started directly, not when it's imported
if __name__ == "__main__":
    main()

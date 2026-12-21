# Latency log

One row per run. Times are in milliseconds (medians unless marked p95/max), skipping the first 30 frames of each run.
"Frame→MIDI" is the time from a camera frame arriving to its MIDI being sent (your code only; the camera's own delay is not included). "0/1/2 hands" is the Frame→MIDI median with that many hands visible.

| Run | Length (s) | FPS | Frame→MIDI median | p95 | max | 0 hands | 1 hand | 2 hands | Camera wait | Detection | Gesture | MIDI | Draw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-20_20-35-04 | 98.2 | 14.7 | 26.17 | 28.13 | 42.69 | 17.02 | 29.21 | 26.74 | 22.85 | 25.99 | 0.13 | 0.01 | 21.26 |

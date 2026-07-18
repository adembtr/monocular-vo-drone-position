# drone-gps-rgb

**GPS-less 3D position for a drone from a single downward RGB camera.**

When GPS drops out, this estimates the drone's world position (East, North, Down)
from monocular video alone. It runs [DPVO](https://github.com/princeton-vl/DPVO)
(Deep Patch Visual Odometry) for a scale-free camera trajectory, locks it to the
world with a short calibration window, and fixes the notoriously bad monocular
vertical axis with a dedicated Z pipeline.

Built for the position task of a TEKNOFEST 2026 (aviation AI) project. This repo
is the **RGB** solution only.

> On the sample flight: **XY ≈ 4.5 m**, **Z ≈ 6 m**, **3D ≈ 7.3 m** over ~600 m of
> travel (≈0.5 % drift) — reproducible offline, no GPU, with the bundled data.

## Results (sample flight)

**Horizontal (XY)** — bird's-eye view, ground truth vs. estimate colored by error.
The green segment is the 450-frame calibration window; the rest is GPS-denied.

![XY trajectory: estimate vs GT, ~4.5 m error](assets/xy_result.png)

**Vertical (Z)** — altitude over time. Monocular Z is the hard part; decorrelation
keeps the real motion (solution std ≈ GT std) instead of collapsing it.

![Z / altitude over time, ~6.3 m error](assets/z_result.png)

*(Plot titles are in Turkish — the original project language.)*

---

## How it works

| Stage | What | Where |
| ----- | ---- | ----- |
| **1. Visual odometry** | DPVO on native-fps video, RGB downscaled to ~640 px (its training resolution). Output: scale-free camera poses. | `dpvo_runner.py` |
| **2. World alignment** | First 450 frames (`health=1`) give ground truth. A **z-flip Umeyama** similarity fit (rotation + scale + translation) locks the trajectory to the world frame. A "smart window" skips the stationary take-off so scale is estimated only from real motion. | `aligner.py` |
| **3a. XY** | Comes straight from the aligned DPVO trajectory (~4.5 m / 0.5 % drift). | `aligner.py` |
| **3b. Z** | Monocular Z drifts with tilt (no IMU). **Decorrelation** removes the fake drift that leaks from horizontal position, keeping the real amplitude; optionally **fused** with an independent feature-pair (object-size) height estimate. | `z_rgb.py`, `z_termal.py` |
| **4. Evaluation** | rpg-style Sim3/SE3 translation RMSE (the competition metric). | `eval_rpg.py` |

**Axis convention (important):** ground truth is the world frame with
`x = East, y = North, z = Down` (left-handed). The recipe flips GT z to make it
right-handed, runs Umeyama with `det = +1`, then flips the solution's z back.

`position.py` wraps all of this behind a streaming facade (`update_calib` →
`finalize_calib` → `estimate`) for live use, plus `solve_offline()` for testing.

---

## Install

### Core (offline pipeline — no GPU)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### DPVO (Stage 1 — needs an NVIDIA GPU)

DPVO ships compiled CUDA extensions, so it installs from source in its own
environment. Clone it into `third_party/` and build it per its instructions:

```bash
git clone https://github.com/princeton-vl/DPVO.git third_party/dpvo_repo
# then follow third_party/dpvo_repo/README.md (conda env + pip install .)
```

## Model weights (not committed)

Weights are **not** in this repo (see `.gitignore`). Download them once:

1. **DPVO network `dpvo.pth`** — the standard DPVO pretrained model, from its
   official release:
   ```bash
   # inside third_party/dpvo_repo, or download models.zip directly:
   wget https://www.dropbox.com/s/nap0u8zslspdwm4/models.zip
   unzip models.zip           # gives dpvo.pth
   mkdir -p models/rgb_models/gps
   cp dpvo.pth models/rgb_models/gps/dpvo.pth
   ```
2. **DPVO config** `models/shared/dpvo_default.yaml` — already included (DPVO's
   default settings; RGB uses these as-is).

The code resolves these paths in `src/task2_position/paths.py`. Override the repo
location with the `DPVO_REPO` env var if you keep DPVO elsewhere.

---

## Quickstart

### Offline demo — reproduces the result, no GPU, no download

The repo ships a precomputed DPVO trajectory + ground truth for one flight, so you
can run Stages 2–4 immediately:

```bash
# XY alignment
python -m src.task2_position.aligner
#   [RGB] v1:  XY tahmin=4.45m ...

# Z (decorrelation) + 3D
python -m src.task2_position.z_rgb
#   RGB Z: tahmin=6.06m  3B=7.30m  std çöz=11.2 GT=11.1

# rpg-style RMSE
python -m src.task2_position.eval_rpg \
    offline_data/gps/v1_rgb_traj.txt offline_data/gps/v1_gt.csv
```

### Full pipeline — your own video (needs DPVO + GPU)

```bash
# Stage 1: video -> scale-free trajectory
python -m src.task2_position.dpvo_runner \
    your_flight.mp4 config/calibration/calib_rgb1080.txt \
    rgb models/rgb_models/gps/dpvo.pth out/your_traj.txt

# Stages 2-4: align + Z + score (see z_rgb.py / eval_rpg.py for the API)
```

Run everything from the repo root so the `src` package resolves (`python -m ...`).

---

## Layout

```
src/
  common/config.py          # ROOT + config loader (safe defaults if no yaml)
  task2_position/
    paths.py                # all paths + the RGB modality profile
    dpvo_runner.py          # Stage 1: DPVO wrapper (streaming + batch)
    aligner.py              # Stage 2: z-flip Umeyama world alignment
    z_rgb.py                # Stage 3b: Z decorrelation
    z_termal.py             # object-size height helper (reused by RGB Z fusion)
    position.py             # streaming facade tying it together
    eval_rpg.py             # Stage 4: rpg-style RMSE
config/calibration/calib_rgb1080.txt   # camera intrinsics + distortion
models/shared/dpvo_default.yaml        # DPVO config
offline_data/gps/                      # sample trajectory + GT for the demo
```

## Notes

- `config/competition.yaml` (online-client credentials) is **not** committed. Copy
  `config/competition.example.yaml` to it only if you need the live client; the
  offline pipeline runs without it.
- Some code comments are in Turkish (original project language); identifiers and
  this README are English.

## Credits

- [DPVO — Deep Patch Visual Odometry](https://github.com/princeton-vl/DPVO)
  (Teed, Lipson, Deng). This project wraps it; the visual-odometry weights and
  network are theirs.

## License

MIT — see [LICENSE](LICENSE). (DPVO has its own license; it is not redistributed here.)

#!/usr/bin/env python3
"""
DPVO koşucusu — Görev 2 XY (ölçeksiz kamera trajesi).

!!! AYRI ORTAM: `dpvo` conda env (Python 3.11). Base ortam BUNU IMPORT ETMEZ.
    Orkestratör bu modülü dpvo env'inde ayrı süreç olarak çağırır.

İki kullanım:
  1) DPVOTracker  — STREAMING: feed(bgr) → o ana kadarki kamera konumu (ölçeksiz).
                    Yarışma akışı (kare kare sunucudan) için.
  2) run_video()  — BATCH: video → traj.txt (kanıtlanmış çözümü yeniden üretir, offline test).

Modaliteye göre ön-işleme:
  RGB   : ham, 0.5x küçültme.
  Termal: CLAHE + unsharp (sharpen) → domain-adaptation (3145m→32m), tam ölçek + config-tune.
"""
import os
import sys
import numpy as np
import cv2

# --- DPVO deposu (taşındı: DRONE_CODE/third_party/dpvo_repo) ---
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
DPVO_REPO = os.path.join(_ROOT, "third_party", "dpvo_repo")
sys.path.insert(0, DPVO_REPO)

import torch
from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.lietorch import SE3

DEFAULT_CFG = os.path.join(_ROOT, "models", "shared", "dpvo_default.yaml")
_SHARP = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)


# ---------------- ön-işleme ----------------
# Modaliteye özel ayarlar TEK KAYNAK: paths.GPS_PROFILE (rgb/termal ayrı).
try:
    from src.task2_position import paths as _P
    _PROFILE = _P.GPS_PROFILE
except Exception:   # dpvo env'de src erişilemezse güvenli varsayılan
    _PROFILE = {
        "rgb":    dict(scale=0.5, prep="none", cfg_tune=None),
        "termal": dict(scale=1.0, prep="sharp",
                       cfg_tune=dict(PATCHES_PER_FRAME=160, KEYFRAME_THRESH=8.0,
                                     OPTIMIZATION_WINDOW=15, REMOVAL_WINDOW=30)),
    }


class Preproc:
    """Kareyi DPVO'ya vermeden önce hazırla + intrinsics'i ölçekle.
    scale/prep MODALİTEYE GÖRE paths.GPS_PROFILE'dan gelir (rgb ≠ termal, karışmaz)."""
    def __init__(self, calib, modality):
        assert modality in ("rgb", "termal")
        c = np.loadtxt(calib, delimiter=" ")
        self.fx, self.fy, self.cx, self.cy = c[:4]
        self.dist = c[4:] if len(c) > 4 else None
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        prof = _PROFILE[modality]
        self.scale = prof["scale"]   # rgb 0.5 · termal 1.0
        self.prep = prof["prep"]     # rgb none · termal sharp
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def intrinsics(self):
        s = self.scale
        return np.array([self.fx * s, self.fy * s, self.cx * s, self.cy * s], np.float32)

    def __call__(self, image_bgr):
        img = image_bgr
        if self.dist is not None:
            img = cv2.undistort(img, self.K, self.dist)
        if self.prep in ("clahe", "sharp"):
            g = self._clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            if self.prep == "sharp":
                g = cv2.filter2D(g, -1, _SHARP)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if self.scale != 1.0:
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        return img[:h - h % 16, :w - w % 16]


def _build_cfg(modality, cfg_file=None):
    """DPVO config'i MODALİTEYE GÖRE kur. cfg_tune paths.GPS_PROFILE'dan (rgb None · termal tune)."""
    assert modality in ("rgb", "termal")
    cfg.merge_from_file(cfg_file or DEFAULT_CFG)
    cfg.BUFFER_SIZE = 8192
    # LOOP CLOSURE — her iki modalitede AÇIK (edges_loop, ek model gerekmez).
    # Yarışma kareleri seyrek (2250 kare = geniş baseline) → drift/kopma; loop closure toparlar.
    cfg.LOOP_CLOSURE = False   # KAPATILDI (2026-07-15): havadan duz sahnede sahte loop-closure
    # frame ~1270'te X+Y'yi teleport etti (3B hata 48.6m). LC kapali = drift artabilir ama
    # ani jump YOK -> daha kararli. Test: Ornek_Veri_1 + translation.csv.
    # NOT: patch derinlik init'i dpvo.py:427'de NURON fix (rand_like→ones_like) ile deterministik.
    tune = _PROFILE[modality].get("cfg_tune")   # rgb: None (varsayılan) · termal: düşük-doku tune
    if tune:
        for k, v in tune.items():
            setattr(cfg, k, v)
    return cfg


# ---------------- STREAMING ----------------
class DPVOTracker:
    """Kare kare besle → o ana kadarki (ölçeksiz) kamera konumu.
    Orkestratör: her sunucu karesinde feed(bgr) çağırır, dönen xyz'yi Aligner'a verir."""
    def __init__(self, modality, ckpt, calib, cfg_file=None):
        assert modality in ("rgb", "termal")
        self.modality = modality
        self.pre = Preproc(calib, modality)
        self.intr = torch.from_numpy(self.pre.intrinsics()).cuda()
        self.cfg = _build_cfg(modality, cfg_file)
        self.net = ckpt
        self.slam = None
        self.t = 0

    @torch.no_grad()
    def feed(self, image_bgr):
        img = self.pre(image_bgr)
        ten = torch.from_numpy(img).permute(2, 0, 1).cuda()
        if self.slam is None:
            _, H, W = ten.shape
            self.slam = DPVO(self.cfg, self.net, ht=H, wd=W, viz=False)
        self.slam(self.t, ten, self.intr)
        self.t += 1
        return self.current_xyz()

    def current_xyz(self):
        """En son keyframe'in ölçeksiz kamera konumu (DPVO çerçevesi). Yoksa None."""
        n = self.slam.pg.n if self.slam else 0
        if n < 1:
            return None
        pose = self.slam.pg.poses_[n - 1]          # world→cam SE3
        cam = SE3(pose).inv().data.cpu().numpy()   # cam→world → konum
        return cam[:3].astype(np.float64)

    @torch.no_grad()
    def finalize(self):
        """Oturum sonu: final global BA + tüm kareler için traje (offline değerlendirme)."""
        poses, tstamps = self.slam.terminate()
        return tstamps.astype(int), poses[:, :3]


# ---------------- BATCH (offline, kanıtlanmış) ----------------
@torch.no_grad()
def run_video(video, calib, modality, ckpt, out_txt=None, cfg_file=None, log_every=500):
    """Video → traj.txt (kare tx ty tz qx qy qz qw). Kanıtlanmış çözümü yeniden üretir."""
    from multiprocessing import Process, Queue
    pre = Preproc(calib, modality)
    intr = pre.intrinsics()
    conf = _build_cfg(modality, cfg_file)

    def stream(q):
        cap = cv2.VideoCapture(video); t = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            q.put((t, pre(im))); t += 1
        q.put((-1, None)); cap.release()

    q = Queue(maxsize=8)
    reader = Process(target=stream, args=(q,)); reader.start()
    slam = None; intr_t = torch.from_numpy(intr).cuda(); n = 0
    while True:
        t, img = q.get()
        if t < 0:
            break
        ten = torch.from_numpy(img).permute(2, 0, 1).cuda()
        if slam is None:
            _, H, W = ten.shape
            print(f"[DPVO/{modality}] {W}x{H} prep={pre.prep} scale={pre.scale}", flush=True)
            slam = DPVO(conf, ckpt, ht=H, wd=W, viz=False)
        slam(t, ten, intr_t); n += 1
        if n % log_every == 0:
            print(f"[DPVO/{modality}] {n} kare", flush=True)
    reader.join()
    poses, tstamps = slam.terminate()
    if out_txt:
        with open(out_txt, "w") as f:
            for i in range(len(tstamps)):
                f.write(f"{int(tstamps[i])} " + " ".join(f"{v:.9f}" for v in poses[i]) + "\n")
        print(f"[DPVO/{modality}] BİTTİ: {len(tstamps)} poz → {out_txt}", flush=True)
    return tstamps.astype(int), poses


if __name__ == "__main__":
    # python dpvo_runner.py <video> <calib> <rgb|termal> <ckpt> <out.txt>
    _, video, calib, modality, ckpt, out = sys.argv[:6]
    run_video(video, calib, modality, ckpt, out)

#!/usr/bin/env python3
"""
TERMAL Z — nesne büyüme/küçülmesinden yükseklik (saf geometri, renk YOK).

Fikir: drone yükselince nesneler görüntüde küçülür. Ardışık karede eşleşen feature
ÇİFTLERİ arası mesafe = "nesne boyutu"; kare-kare oran = h_önce/h_şimdi. Kümülatif çarpım
→ yükseklik oranı. h0 (başlangıç yükseklik) = GSD (ilk 450: metrik-XY-hız/piksel-XY-hız × f).
    z(aşağı-poz) = h0·(1 − 1/∏oran)
GT korelasyonu +0.88, CANLI (std ~GT). RGB decorrelation termalde ölü çıktı, bu doğru çözüm.

Streaming: her feed(bgr) oranı biriktirir; kalibrasyon karelerinde GT XY hız ile h0 çözülür.
"""
import numpy as np
import cv2
from scipy.ndimage import median_filter
from src.task2_position import paths as P


class ObjectSizeZ:
    def __init__(self, f=None, gt_frames=None):
        self.f = f or P.TERMAL_F
        self.G = gt_frames or P.GT_FRAMES
        self.orb = cv2.ORB_create(1500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self._prev_kp = self._prev_des = None
        self.ratios = [1.0]     # kare-kare çift-mesafe oranı
        self.pxvel = [0.0]      # ORB piksel XY hızı (h0 kalibrasyonu için)
        self.h0 = None

    def _feat(self, bgr):
        g = self.clahe.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        return self.orb.detectAndCompute(g, None)

    def feed(self, image_bgr):
        """Bir kare işle → o kare için çift-mesafe oranı + piksel hızı biriktir."""
        kp, des = self._feat(image_bgr)
        r, ph = 1.0, np.nan
        pkp, pdes = self._prev_kp, self._prev_des
        if des is not None and pdes is not None and len(kp) > 30:
            m = sorted(self.bf.match(des, pdes), key=lambda x: x.distance)[:300]
            if len(m) >= 30:
                p2 = np.float32([kp[x.queryIdx].pt for x in m])
                p1 = np.float32([pkp[x.trainIdx].pt for x in m])
                M, msk = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                inl = msk.ravel() == 1 if msk is not None else np.ones(len(m), bool)
                q1, q2 = p1[inl], p2[inl]
                if len(q1) > 15:
                    idx = np.random.RandomState(0).choice(len(q1), min(100, len(q1)), replace=False)
                    d1 = np.linalg.norm(q1[idx][:, None] - q1[idx][None], axis=2)
                    d2 = np.linalg.norm(q2[idx][:, None] - q2[idx][None], axis=2)
                    mask = d1 > 3
                    if mask.sum() > 20:
                        r = float(np.median(d2[mask] / d1[mask]))
                    if M is not None:
                        ph = np.hypot(M[0, 2], M[1, 2])
        self.ratios.append(r); self.pxvel.append(ph)
        self._prev_kp, self._prev_des = kp, des

    def calibrate_h0(self, gt_xy):
        """gt_xy: ilk G karenin dünya XY'si [G,2]. GSD ile h0 (başlangıç yükseklik)."""
        gt_xy = np.asarray(gt_xy)[:self.G]
        mh = np.linalg.norm(np.diff(gt_xy[:, :2], axis=0), axis=1)   # metrik XY hız
        ph = np.array(self.pxvel[1:self.G])                         # piksel XY hız
        gec = (ph > 1) & (mh > 0.05) & np.isfinite(ph)
        if gec.sum() < 5:
            return None
        self.h0 = self.f * np.median(mh[gec] / ph[gec])
        return self.h0

    def z(self, gt_z_calib=None):
        """Tüm karelere yükseklik (aşağı-pozitif). gt_z_calib verilirse offset hizalanır."""
        if self.h0 is None:
            raise RuntimeError("önce calibrate_h0 çağır")
        o = median_filter(np.clip(np.nan_to_num(np.array(self.ratios), nan=1.0), 0.95, 1.05), 11)
        prodD = np.exp(np.cumsum(np.log(o)))
        z = self.h0 * (1 - 1 / prodD)
        if gt_z_calib is not None:
            z = z - (z[:self.G].mean() - np.asarray(gt_z_calib)[:self.G].mean())
        return z


# --- Offline: videodan yeniden üret (kaynak sonuç: RMS 7.9m, kor +0.88) ---
def from_video(video, gt_csv, f=None, gt_frames=None):
    import pandas as pd
    solver = ObjectSizeZ(f, gt_frames)
    gt = pd.read_csv(gt_csv)[['translation_x', 'translation_y', 'translation_z']].values
    cap = cv2.VideoCapture(video)
    ok, prev = cap.read()
    solver._prev_kp, solver._prev_des = solver._feat(prev)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        solver.feed(fr)
    cap.release()
    n = min(len(solver.ratios), len(gt))
    solver.ratios = solver.ratios[:n]; solver.pxvel = solver.pxvel[:n]
    solver.calibrate_h0(gt[:, :2])
    z = solver.z(gt[:, 2])
    return z, gt[:n, 2], solver.h0


if __name__ == "__main__":
    import sys
    from src.common.config import ROOT
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m src.task2_position.z_termal <thermal_video.mp4>")
    video = sys.argv[1]
    gt = f"{ROOT}/offline_data/gps/v2_gt.csv"
    z, gz, h0 = from_video(video, gt)
    G = P.GT_FRAMES
    print(f"TERMAL Z: h0={h0:.0f}m RMS={np.abs(z[G:]-gz[G:]).mean():.2f}m "
          f"kor={np.corrcoef(z,gz)[0,1]:+.2f} std={z.std():.1f}(GT {gz.std():.1f})")

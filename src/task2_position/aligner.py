#!/usr/bin/env python3
"""
DPVO kamera-çerçevesi (ölçeksiz) trajeyi DÜNYA çerçevesine hizalar.

Eksen: GT = dünya (x=Doğu, y=Kuzey, z=AŞAĞI, SOL-el). Reçete:
    GT z'yi çevir (sol→sağ-el) → Umeyama (det=+1) → çözümün z'sini geri çevir.
İlk GT_FRAMES kare (health=1) ile kalibrasyon. GT tekrar gelirse (health=1 döner)
yeniden kalibre → drift sıfırlanır.

Saf numpy — base ortamda çalışır (DPVO worker'dan gelen pozları tüketir).
"""
import numpy as np
from src.task2_position import paths as P


def umeyama(src, dst):
    """dst ≈ s·R·src + t (3B benzerlik, det=+1 zorlar). R, s, t döner."""
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    C = D.T @ S / len(src)
    U, sv, Vt = np.linalg.svd(C)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(sv) @ E) / (S ** 2).sum() * len(src)
    t = md - s * R @ ms
    return R, s, t


def fit_recipe(pred, gt, G=None):
    """pred (kamera çerç, ölçeksiz) [N,3], gt (dünya, sol-el) [N,3] → (R, s, t).
    İlk G kareyle kalibre eder (None → hepsi). z-çevir reçetesi uygulanır."""
    G = G or len(pred)
    gr = gt.copy(); gr[:, 2] *= -1            # sol-el → sağ-el
    return umeyama(pred[:G], gr[:G])


def apply_recipe(pred, R, s, t):
    """Ölçeksiz pozları dünya çerçevesine taşı (z geri sol-el)."""
    al = (s * (R @ np.asarray(pred).reshape(-1, 3).T)).T + t
    al[:, 2] *= -1
    return al


MOVE_START_M = 3.0   # kalkistan bu kadar (m) uzaklasinca "hareket basladi" sayilir


def movement_start_idx(gt, min_move_m=MOVE_START_M):
    """DURGUN KALKIS KAPISI (saf matematik, GPU yok).
    Kalkis noktasindan (ilk GT karesi) XY uzakligi ilk kez min_move_m'yi gecen kare index'i.
    Durgun karede kameralar arasi baseline yok -> DPVO olcegi cikmaz, Umeyama'yi bozar;
    o yuzden scale kalibrasyonuna SADECE bu index'ten sonraki (hareketli) kareler girer.
    GT kalibrasyon doneminde (health=1) zaten mevcut -> ek maliyet ~0."""
    gt = np.asarray(gt, float)
    d = np.linalg.norm(gt[:, :2] - gt[0, :2], axis=1)
    idx = np.where(d > min_move_m)[0]
    return int(idx[0]) if len(idx) else 0


def fit_recipe_smart(pred, gt, G=None, min_len=200, move_thresh=0.05):
    """AKILLI kalibrasyon (2026-07-10): ilk G karenin TAMAMI yerine, drone'un gerçekten
    hareket ettiği alt-pencereyle kalibre → durgun kalkış karelerini atla.
    Termalde 3B RMSE 46→32m (test edildi). RGB'yi de bozmaz (zaten hareket erken başlar).
    Döner: (R, s, t, (w0, w1)).

    Kriter: GT hareketinin başladığı kareyi bul (durgun kalkışı geç), oradan G'ye kadar
    en düşük iç-tutarlılık (residual/yol) veren pencereyi seç."""
    G = G or len(pred)
    pred = np.asarray(pred, float); gt = np.asarray(gt, float)
    gstep = np.linalg.norm(np.diff(gt[:G, :2], axis=0), axis=1)   # GT kare-arası XY hareket
    # hareket başlangıcı: 20-karelik pencerenin %60'ı eşik üstü olan ilk yer
    w0_start = 0
    for i in range(len(gstep)):
        if gstep[i:i + 20].mean() > move_thresh and (gstep[i:i + 20] > move_thresh).mean() > 0.5:
            w0_start = i; break
    gr = gt.copy(); gr[:, 2] *= -1
    best = None
    for w0 in range(max(0, w0_start - 20), G - min_len, 25):
        for w1 in (G, G - 50):
            if w1 - w0 < min_len:
                continue
            idx = np.arange(w0, w1)
            R, s, t = umeyama(pred[idx], gr[idx])
            res = np.linalg.norm((s * (R @ pred[idx].T)).T + t - gr[idx], axis=1).mean()
            gt_yol = np.linalg.norm(gt[idx][-1, :2] - gt[idx][0, :2]) + 1e-6
            skor = res / gt_yol      # düşük = iyi (yola göre normalize residual)
            if best is None or skor < best[0]:
                best = (skor, w0, w1, R, s, t)
    if best is None:   # güvenli fallback
        R, s, t = fit_recipe(pred, gt, G)
        return R, s, t, (0, G)
    return best[3], best[4], best[5], (best[1], best[2])


class Aligner:
    """Akış (streaming) hizalayıcı.
    - push_gt(pred, gt): kalibrasyon karesi ekle (health=1).
    - calibrate(): biriken GT çiftleriyle R,s,t çöz.
    - transform(pred): tek/çok pozu dünya çerçevesine çevir.
    GT tekrar gelirse yeni pencereyle calibrate() → drift reset.
    """
    def __init__(self, gt_frames=None, smart=True):
        self.G = gt_frames or P.GT_FRAMES
        self.smart = smart   # akıllı pencere (durgun kalkışı atla) — termalde 46→32m
        self._pred = []      # kalibrasyon: ölçeksiz pozlar
        self._gt = []        # kalibrasyon: dünya GT
        self.R = self.s = self.t = None
        self.window_used = None   # akıllı seçilen (w0, w1)
        self.move_start_idx = 0   # hareket kapısının attığı durgun kare sayısı

    @property
    def ready(self):
        return self.R is not None

    def push_gt(self, pred_xyz, gt_xyz):
        self._pred.append(np.asarray(pred_xyz, float).reshape(3))
        self._gt.append(np.asarray(gt_xyz, float).reshape(3))

    def calibrate(self, window=None):
        """Biriken (pred, gt) çiftleriyle reçeteyi çöz. window: son N çift (drift reset).
        smart=True (varsayılan) → akıllı pencere (durgun kalkışı atla)."""
        if len(self._pred) < 3:
            return False
        pred = np.stack(self._pred); gt = np.stack(self._gt)
        if window:
            pred, gt = pred[-window:], gt[-window:]
        else:
            # HAREKET KAPISI: kalkistan >MOVE_START_M uzaklasana kadarki durgun kareleri
            # scale'e KATMA (baseline yok -> scale cikmaz). health=0'a kadarki hareketli
            # kareler kalir. Yeterli hareketli kare kalirsa uygula, yoksa hepsini kullan.
            s0 = movement_start_idx(gt, MOVE_START_M)
            if len(gt) - s0 >= 100:
                pred, gt = pred[s0:], gt[s0:]
            self.move_start_idx = s0
        if self.smart and len(pred) >= 250 and not window:
            self.R, self.s, self.t, self.window_used = fit_recipe_smart(pred, gt, G=len(pred))
        else:
            self.R, self.s, self.t = fit_recipe(pred, gt, G=len(pred))
        return True

    def transform(self, pred_xyz):
        """Ölçeksiz poz(lar) → dünya çerçevesi [.,3]. Kalibre değilse None."""
        if not self.ready:
            return None
        return apply_recipe(pred_xyz, self.R, self.s, self.t)


# --- Offline doğrulama (kaynak sonuçlarını yeniden üret) ---
def _selftest(traj_path, gt_csv, G=None):
    import pandas as pd
    G = G or P.GT_FRAMES
    t = np.loadtxt(traj_path); kare = t[:, 0].astype(int); pred = t[:, 1:4]
    gt_all = pd.read_csv(gt_csv)[['translation_x', 'translation_y', 'translation_z']].values
    kare = kare[kare < len(gt_all)]; pred = pred[:len(kare)]; gt = gt_all[kare]
    R, s, tt = fit_recipe(pred, gt, G)
    al = apply_recipe(pred, R, s, tt)
    exy = np.linalg.norm(al[G:, :2] - gt[G:, :2], axis=1).mean()
    print(f"  XY tahmin={exy:.2f}m  (Doğu {np.abs(al[G:,0]-gt[G:,0]).mean():.2f} / "
          f"Kuzey {np.abs(al[G:,1]-gt[G:,1]).mean():.2f})  kalib={np.linalg.norm(al[:G,:2]-gt[:G,:2],axis=1).mean():.2f}")
    return kare, al, gt


if __name__ == "__main__":
    import os
    d = os.path.join(P.ROOT if hasattr(P, "ROOT") else ".", "")
    from src.common.config import ROOT
    g = os.path.join(ROOT, "offline_data", "gps")
    print("[RGB] v1:");    _selftest(f"{g}/v1_rgb_traj.txt", f"{g}/v1_gt.csv")
    print("[TERMAL] v2:"); _selftest(f"{g}/termal_cfg_sharp_traj.txt", f"{g}/v2_gt.csv")

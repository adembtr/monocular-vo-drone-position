#!/usr/bin/env python3
"""
RGB Z — DECORRELATION (DPVO z'sindeki eğim driftini yataydan dik-hale getirir).

Problem: DPVO XY mükemmel ama Z eğim driftinden bozuk (IMU yok). z-hatası ↔ yatay
pozisyon kor −0.835; AMA kare-arası Δz GT ile +0.879 → gerçek hareket var, sadece drift.
Yöntem: z_düz = z_DPVO − (A·x + B·y + C·kümülatif_yol) + sabit  → sahte drift gider,
genlik korunur. İlk G düz uçuş z-ÖLÇEK kalibrasyonuna izin vermez → sadece OFFSET.
Sonuç (2026-V1): Z 11.1m → 6.3m, std ~GT (canlı).
"""
import numpy as np
from src.task2_position import paths as P


def decorrelate_z(al, gt=None, G=None):
    """al: dünya çerçevesi hizalı traje [N,3] (Aligner çıktısı, z=DPVO ham z).
    gt verilirse ilk G ile offset hizalanır. Düzeltilmiş z [N] döner."""
    G = G or P.GT_FRAMES
    al = np.asarray(al, float)
    x, y = al[:, 0], al[:, 1]
    kumyol = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(al[:, :2], axis=0), axis=1))])
    X = np.column_stack([x, y, kumyol, np.ones(len(al))])
    cf = np.linalg.lstsq(X, al[:, 2], rcond=None)[0]
    z = al[:, 2] - X @ cf + cf[-1]
    if gt is not None:
        z = z - (z[:G].mean() - np.asarray(gt)[:G, 2].mean())
    return z


if __name__ == "__main__":
    import pandas as pd
    from src.common.config import ROOT
    from src.task2_position.aligner import fit_recipe, apply_recipe
    g = f"{ROOT}/offline_data/gps"
    t = np.loadtxt(f"{g}/v1_rgb_traj.txt"); kare = t[:, 0].astype(int); pred = t[:, 1:4]
    gt_all = pd.read_csv(f"{g}/v1_gt.csv")[['translation_x', 'translation_y', 'translation_z']].values
    kare = kare[kare < len(gt_all)]; pred = pred[:len(kare)]; gt = gt_all[kare]
    R, s, tt = fit_recipe(pred, gt); al = apply_recipe(pred, R, s, tt)
    z = decorrelate_z(al, gt); al[:, 2] = z
    G = P.GT_FRAMES
    print(f"RGB Z: tahmin={np.abs(al[G:,2]-gt[G:,2]).mean():.2f}m  "
          f"3B={np.linalg.norm(al[G:]-gt[G:],axis=1).mean():.2f}m  "
          f"std çöz={z.std():.1f} GT={gt[:,2].std():.1f}")

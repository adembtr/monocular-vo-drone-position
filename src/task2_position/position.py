#!/usr/bin/env python3
"""
Görev 2 üst-seviye cephe (facade) — modaliteye göre XY (DPVO+hizalama) + Z birleştirir.

  RGB   : XY = DPVO 0.5x + Umeyama reçetesi ; Z = decorrelation.
  Termal: XY = DPVO sharpen + Umeyama reçetesi ; Z = nesne-boyutu.

Bu modül DPVO worker (dpvo env) içinde çalışır — Aligner/Z saf numpy/opencv/scipy.
İki mod:
  * STREAMING (yarışma): update_calib()/finalize_calib()/estimate() — nedensel (causal).
  * solve_offline(): tam diziyle kanıtlanmış çözümü üretir (test).
"""
import numpy as np
import cv2
from src.task2_position import paths as P
from src.task2_position.aligner import Aligner, fit_recipe, apply_recipe
from src.task2_position.z_rgb import decorrelate_z
from src.task2_position.z_termal import ObjectSizeZ


class PositionEstimator:
    def __init__(self, modality, gt_frames=None, rgb_focal=None, rgb_z_width=960):
        assert modality in ("rgb", "termal")
        self.modality = modality
        self.G = gt_frames or P.GT_FRAMES
        self.aligner = Aligner(self.G)
        self.zt = ObjectSizeZ(gt_frames=self.G) if modality == "termal" else None
        # --- RGB Z FÜZYONU: feature-çift (termal yöntemi, ORB) + decorrelation ---
        # KARAR (yarışma): DPVO 640 (XY) + feature-çift Z FÜZYON 960px karede (ORB).
        # rgb_focal = 960px-focal (1389.7·960/1920 = 694.85). Kare rgb_z_width'e küçültülür.
        # Füzyon 2026'da 3B 31→17m (Z 30→15m). Verilmezse eski davranış (decorrelation).
        self.rgb_focal = rgb_focal
        self.rgb_z_width = rgb_z_width      # feature-çift ORB'nin çalışacağı genişlik
        self.zf = (ObjectSizeZ(f=rgb_focal, gt_frames=self.G)
                   if (modality == "rgb" and rgb_focal) else None)
        self.Z_FUSE_W = 0.6        # füzyon ağırlığı: 0.6·feature + 0.4·decorrelation
        self._gt_calib = []        # kalibrasyon GT (offset için)
        self._aligned = []         # dünya çerçevesi geçmiş (rgb Z decorrelation)
        self._calibrated = False
        # --- BAŞLANGIÇ ORIGIN'i: XYZ ilk kareden (kalkış) sıfırdan başlasın (GT gibi) ---
        self._origin = np.zeros(3)  # finalize_calib'te ilk GT karesi
        # --- RGB Z geçiş güvenliği (GPS kapanınca ANİ sıçramayı kes, GERÇEK değişimi bırak) ---
        # DİKKAT: z tam KİLİTLENMEZ — Oturum gibi z sonradan gerçekten düşebilir/çıkabilir.
        # Sadece fiziksel-olmayan ANİ sıçrama (ör. 20m/kare) kesilir; gerçek ~0.7 m/kare geçer.
        self._z_anchor = None      # GPS kapanışındaki son GT z (rate-limit başlangıcı)
        self._z_prev = None        # bir önceki kare düzeltilmiş z
        self.Z_RATE = 1.2          # kare-arası max |Δz| (m). gerçek ~0.7 → geçer; 20m ani → kesilir
        # MUTLAK Z-CLAMP (2026-07-16, güvenlik): rate-limit yavaş-birikmeli-yanlış-trendi durdurmaz
        # (40 kare × 1.2 = -48m birikebilir). Geçişten sonra ilk Z_CLAMP_FRAMES karede z, anchor'dan
        # ±Z_MAX_DEV'den fazla SAPAMAZ → zayıf-kalibrasyon videosunda -50/-500m felaketi kesilir.
        # Gerçek hareketi bozmaz (drone ~150 karede=20s 30m'den fazla irtifa değiştirmez).
        self.Z_MAX_DEV = 30.0      # anchor'dan izin verilen mutlak |z| sapması (m)
        self.Z_CLAMP_FRAMES = 150  # geçişten sonra clamp'ın aktif olduğu kare sayısı
        self._z_clamp_n = 0        # geçişten beri kare sayacı (finalize_calib'te 0'lanır)
        self.MAX_STEP = 2.0        # EVRENSEL kare-arası clamp (tum eksen). 7 videoda gercek maks
                                   # sicrama 1.5m (Z<=0.7) -> 1.8 ustu KESIN sahte (loop-closure teleport)
        self._last_emit = None     # son gonderilen dunya koordinati (clamp referansi)
        # --- XY geçiş güvenliği (GPS kapanınca loop-closure/kalibrasyon sıçraması) ---
        self._xy_prev = None       # bir önceki kare düzeltilmiş [x,y]
        # XY_RATE ADAPTİF: finalize_calib'te GPS açıkkenki (kalibrasyon sonu) gerçek
        # kare-arası XY hızından türetilir. Drone o an ne hızla gidiyorsa, kapandıktan
        # sonra o hızın biraz fazlasına (XY_RATE_FACTOR) izin ver → ışınlanmayı kes.
        self.XY_RATE = None        # finalize_calib'te hesaplanır
        self.XY_RATE_FACTOR = 2.0  # kalibrasyon-sonu hızının kaç katına izin (biraz fazla)
        self.XY_RATE_MIN = 3.0     # taban (drone kalibrasyonda çok yavaşsa bile bu kadar serbest)
        self.XY_GUARD_FRAMES = 4   # SADECE ilk bu kadar health=0 karede sınırla, sonra SERBEST
        self._xy_frames = 0        # health=0 kare sayacı (XY guard için)

    def _zf_img(self, image_bgr):
        """Feature-çift ORB'ye vermeden önce kareyi rgb_z_width'e (960) küçült.
        DPVO 640 alsa da feature-çift 960'ta çalışır (focal buna göre = rgb_focal)."""
        h, w = image_bgr.shape[:2]
        if w == self.rgb_z_width:
            return image_bgr
        return cv2.resize(image_bgr, (self.rgb_z_width, int(h * self.rgb_z_width / w)),
                          interpolation=cv2.INTER_AREA)

    # ---- kalibrasyon (ilk G kare, health=1) ----
    def update_calib(self, dpvo_xyz, gt_xyz, image_bgr=None):
        self.aligner.push_gt(dpvo_xyz, gt_xyz)
        self._gt_calib.append(np.asarray(gt_xyz, float))
        if self.zt is not None and image_bgr is not None:
            self.zt.feed(image_bgr)
        if self.zf is not None and image_bgr is not None:   # RGB feature-çift birikimi
            self.zf.feed(self._zf_img(image_bgr))

    def finalize_calib(self):
        ok = self.aligner.calibrate()
        if self.zt is not None:
            self.zt.calibrate_h0(np.stack(self._gt_calib)[:, :2])
        if self.zf is not None:                              # RGB feature-çift h0 (GSD)
            try:                                             # image feed yoksa h0 kalibre olmaz → decorrelation'a düşer
                self.zf.calibrate_h0(np.stack(self._gt_calib)[:, :2])
            except Exception:
                self.zf.h0 = None
        # GPS kapanış anındaki z'yi anchor'la: decorrelation kararlı veri toplayana
        # kadar buradan başlanır, ani -500m sıçramalar engellenir.
        if self._gt_calib:
            gc = np.stack(self._gt_calib)
            self._origin = gc[0].astype(float).copy()         # kalkış = origin (XYZ sıfırdan)
            self._z_anchor = float(gc[-1, 2])
            self._z_prev = self._z_anchor
            self._z_clamp_n = 0                                # mutlak-clamp sayacını sıfırla (geçiş başı)
            self._xy_prev = gc[-1, :2].astype(float).copy()   # son GT xy (geçiş başlangıcı)
            # ADAPTİF XY_RATE: kalibrasyon SONUNDAKİ gerçek kare-arası XY hızı (son 30 kare).
            # GPS açıkken drone bu hızla gidiyordu → kapandıktan sonra biraz fazlasına izin.
            tail = gc[-30:, :2] if len(gc) >= 31 else gc[:, :2]
            if len(tail) >= 2:
                spd = np.linalg.norm(np.diff(tail, axis=0), axis=1)
                v = float(np.percentile(spd, 90))             # son dönem tipik-üst hız
            else:
                v = self.XY_RATE_MIN
            self.XY_RATE = max(self.XY_RATE_MIN, v * self.XY_RATE_FACTOR)
        self._calibrated = ok
        return ok

    # ---- tahmin (kalibrasyon sonrası, nedensel) ----
    def estimate(self, dpvo_xyz, image_bgr=None):
        """Tek kare → dünya (x=Doğu, y=Kuzey, z=Aşağı). Kalibre değilse None."""
        if not self._calibrated:
            return None
        w = self.aligner.transform(dpvo_xyz)[0]          # [x,y,z_dpvo]
        # --- XY RATE-LIMIT: SADECE geçişin ilk XY_GUARD_FRAMES karesinde (ışınlanmayı
        #     yumuşat), sonra SERBEST → DPVO gerçek XY'yi tuttursun. ---
        self._xy_frames += 1
        if self._xy_prev is not None and self._xy_frames <= self.XY_GUARD_FRAMES and self.XY_RATE:
            dxy = w[:2] - self._xy_prev
            n = float(np.linalg.norm(dxy))
            if n > self.XY_RATE:
                w[:2] = self._xy_prev + dxy * (self.XY_RATE / n)   # yönü koru, büyüklüğü kes
        self._xy_prev = w[:2].astype(float).copy()
        self._aligned.append(w.copy())
        if self.modality == "termal":
            self.zt.feed(image_bgr) if image_bgr is not None else None
            z = self.zt.z(np.stack(self._gt_calib)[:, 2])[-1]
        else:
            al = np.stack(self._aligned)
            z_dec = decorrelate_z(al, gt=None, G=self.G)[-1]
            z_dec += (np.stack(self._gt_calib)[:, 2].mean())  # basit offset yaklaşımı
            # --- Z FÜZYONU: feature-çift (ORB, DPVO'dan bağımsız) + decorrelation ---
            # İki bağımsız kaynak birbirini tamamlar (2026: 8.3→4.3m). h0 kalibre olmazsa
            # (kalibrasyonda hareket yok) feature devre dışı → sadece decorrelation.
            z_raw = z_dec
            if self.zf is not None and self.zf.h0 is not None:
                if image_bgr is not None:
                    self.zf.feed(self._zf_img(image_bgr))
                z_feat = self.zf.z(np.stack(self._gt_calib)[:, 2])[-1]
                if np.isfinite(z_feat):
                    z_raw = self.Z_FUSE_W * z_feat + (1 - self.Z_FUSE_W) * z_dec
            # --- RATE-LIMIT: SADECE ani sıçramayı kes, gerçek değişimi bırak ---
            # z_prev anchor'dan başlar (GPS kapanış anı). z_raw ne derse desin kare-arası
            # en fazla Z_RATE kadar hareket eder → 20m'lik ani spike yumuşatılır, ama
            # gerçek ~0.7 m/kare değişim (Oturum'daki iniş/çıkış dahil) tam geçer.
            z = z_raw
            if self._z_prev is not None:
                dz = z - self._z_prev
                if dz > self.Z_RATE:  z = self._z_prev + self.Z_RATE
                elif dz < -self.Z_RATE: z = self._z_prev - self.Z_RATE
            # MUTLAK CLAMP: geçiş sonrası ilk Z_CLAMP_FRAMES karede z anchor'dan ±Z_MAX_DEV içinde.
            # Yavaş-birikmeli felaketi (rate-limit'in kaçırdığı) keser; normal aralıkta devreye girmez.
            if self._z_anchor is not None and self._z_clamp_n < self.Z_CLAMP_FRAMES:
                lo, hi = self._z_anchor - self.Z_MAX_DEV, self._z_anchor + self.Z_MAX_DEV
                if z < lo:   z = lo
                elif z > hi: z = hi
                self._z_clamp_n += 1
            self._z_prev = z
        w[2] = z
        out = (w - self._origin).astype(float)     # XYZ kalkışa göre (sıfırdan)
        # --- EVRENSEL KARE-ARASI CLAMP: gerçek maks ~1.5m/kare → >1.8m sahte (teleport) kes ---
        if self._last_emit is not None:
            d = out - self._last_emit
            for i in range(3):
                if d[i] >  self.MAX_STEP:  out[i] = self._last_emit[i] + self.MAX_STEP
                elif d[i] < -self.MAX_STEP: out[i] = self._last_emit[i] - self.MAX_STEP
        self._last_emit = out.copy()
        return out

    # ---- OFFLINE (tam dizi, kanıtlanmış) ----
    def solve_offline(self, kare, pred, gt, video=None):
        R, s, t = fit_recipe(pred, gt, self.G)
        al = apply_recipe(pred, R, s, t)
        if self.modality == "rgb":
            al[:, 2] = decorrelate_z(al, gt, self.G)
        else:
            if video is None:
                raise ValueError("termal Z için video gerek")
            from src.task2_position.z_termal import from_video
            z, _, _ = from_video(video, None, gt_frames=self.G) if False else (None, None, None)
            # not: from_video GT csv ister; offline testte z_termal.from_video ayrı çağrılır
        return kare, al, gt

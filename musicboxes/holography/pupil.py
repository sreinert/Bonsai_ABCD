"""Pupil diameter from the eye camera of a holography session (behav/Camera2_*.avi).

The pupil glows from the 2p laser light, so it is a saturated, round blob: per frame, threshold a crop
around the eye (>= a per-session threshold, at most 220, see auto_threshold; the glow is dimmer in some
sessions), close the mask, keep the round bright component (convex-hull circularity >= 0.75,
not touching the crop border) nearest the previous pupil position and take its convex-hull area
(equivalent diameter 2 sqrt(area / pi)) and centre. Run from the repo root:

    python -m musicboxes.holography.pupil 001 holo-001 [--camera Camera2] [--threshold T] [--max-frames N]

Timing. The video cannot be matched frame by frame to the camera TTLs (behav ai13): sub-001 holo-001 has
104,972 frames in both cameras over the whole session (file written 16:46:42 to 18:28:01) but 304,670
TTL rises at 52.6 Hz, i.e. the cameras saved only ~every third trigger (identical counts in both, so
systematic, e.g. triggers faster than exposure + readout). Frames are therefore put on the vDAQ clock in
two steps: (1) a linear map anchored on the laser glow itself, the first and last frame with a glowing
pupil set to the first and last imaging frame (holo_alignment.npz frame_times); (2) a correction with the
photostimulation trains, which brighten the eye during the 0.475 s spiral train: the lag that maximises
the train-locked brightness per window of 52 trains (half-overlapping, ~4.5 min) is smoothed and
subtracted. In holo-001 the linear map drifted from -0.45 s to +0.5 s over the session (frames were not
dropped uniformly), so step 2 matters. Frames are then cleaned (circularity >= 0.85, diameter within 5
MADs of its ~1 s running median) and the diameter is resampled to the imaging frames.

Outputs (<output>/pupil/): pupil_<camera>_raw.npz (tracking only) and pupil_<camera>.npz (per video frame:
diameter_px, area_px, cx, cy, circ, crop_mean, n_bright, ok, valid, time (corrected) and time_linear on
the vDAQ clock; window lags before / after the correction; ROI and threshold; per imaging frame:
diameter_frames) and pupil_<camera>_qc.png in the analysis folder. --no-retrack redoes only the timing
and cleaning from the raw file.

Laser check (laser_check, a standard step for every session): the photostim laser light brightens the
eye in every train, and nothing else logs whether it reached the brain. Runs of trials without iris
brightening are candidate laser-off blocks; each is confirmed only if the reliable targets also fail in
it (confirm_blocks, needs the source session's roi_match). Outputs <output>/laser_check.csv,
laser_check_blocks.csv and laser_check.png; load_holo_session drops confirmed laser-off trials from all
analyses.
"""

import argparse
import json
import subprocess

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from ceph_paths import ceph_path
import musicboxes.holography.holo_io as hio
import musicboxes.holography.holo_functions as holo


def video_path(raw_behav, camera='Camera2'):
    hits = sorted(p for p in raw_behav.glob(f'{camera}_*.avi') if not p.name.startswith('._'))
    if len(hits) != 1:
        raise FileNotFoundError(f'expected one {camera}_*.avi in {raw_behav}, found {[h.name for h in hits]}')
    return hits[0]


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,nb_frames', '-of', 'json', str(path)],
                         capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)['streams'][0]
    return int(s['width']), int(s['height']), int(s['nb_frames'])


def grab(path, t_s, width, height):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t_s:.3f}', '-i', str(path), '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width)


def round_blobs(img, thr, min_area=300, max_area=40000, min_circ=0.75, close_px=5, skip_border=True):
    """Bright round components as (area, cx, cy, circularity), measured on the convex hull: the pupil
    edge is notched by the dark iris crenations, which inflates the raw perimeter. The thresholded mask
    is closed with a close_px ellipse first; components touching the image border (glare in the crop
    corner) are skipped when skip_border. circularity = 4 pi A_hull / P_hull^2."""
    mask = (img >= thr).astype(np.uint8)
    if close_px:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = img.shape
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if skip_border and (x == 0 or y == 0 or x + w >= W or y + h >= H):
            continue
        hull = cv2.convexHull(c)
        a = cv2.contourArea(hull)
        if not min_area <= a <= max_area:
            continue
        p = cv2.arcLength(hull, True)
        circ = 4 * np.pi * a / p ** 2 if p > 0 else 0
        if circ < min_circ:
            continue
        m = cv2.moments(hull)
        out.append((a, m['m10'] / m['m00'], m['m01'] / m['m00'], circ))
    return out


def ring_ratio(img, cx, cy, r):
    """Median brightness of the annulus 1.3-1.8 r around (cx, cy) / median of the disc r/2: ~0.25-0.4 for
    the glowing pupil inside the dark iris, higher for glare on fur or skin."""
    y0, y1 = int(max(cy - 2 * r, 0)), int(min(cy + 2 * r + 1, img.shape[0]))
    x0, x1 = int(max(cx - 2 * r, 0)), int(min(cx + 2 * r + 1, img.shape[1]))
    sub = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    ring, disc = sub[(d >= 1.3 * r) & (d <= 1.8 * r)], sub[d <= r / 2]
    if not len(ring) or not len(disc):
        return np.inf
    return np.median(ring) / max(np.median(disc), 1)


def pupil_candidates(img, thr, min_circ=0.9, max_ring=0.5):
    """Round bright blobs that look like the pupil: convex-hull circularity >= min_circ and a dark
    surround (ring_ratio <= max_ring). Glare on the fur / eyelid can be saturated and roundish (sub-001
    holo-002: circularity 0.76-0.82 at 220, while its pupil glowed only at ~130-160 and never reached
    220), the pupil is 0.91-0.98 with ring ratio ~0.35 in all sessions checked."""
    return [b for b in round_blobs(img, thr, min_circ=min_circ, skip_border=False)
            if ring_ratio(img, b[1], b[2], np.sqrt(b[0] / np.pi)) <= max_ring]


def find_roi(path, width, height, duration_s, thr=None, n_samples=40, margin=3.5,
             locate_thrs=(220, 200, 180, 160, 140, 120, 100), min_hits=5):
    """Median position / radius of the pupil over frames sampled across the video, and the tracking
    threshold.

    Location: the first (highest) of locate_thrs (or thr, when given) at which >= min_hits sampled frames
    hold a pupil candidate (pupil_candidates: very round, dark surround). Scanning down to 100 is needed
    when the glow is dim (sub-001 holo-002: pupil ~130-160, iris ~40-60); requiring the dark surround
    and circularity >= 0.9 stops the scan from locking onto saturated glare, which it did there before
    (crop and threshold were then set on the glare above the eye and nothing was tracked). Positions
    further than 2 radii from the median hit are dropped before the final median. Threshold (when thr
    is None, see auto_threshold): set from the pupil brightness in the sampled frames, because the glow
    intensity varies between sessions (sub-003 holo-002: pupil centre ~185-215, so a fixed 220 found the
    pupil in only 38% of frames and no run was long enough for glow_anchors)."""
    times = np.linspace(0.05, 0.95, n_samples) * duration_s
    frames = [grab(path, t, width, height) for t in times]
    for locate_thr in ((thr,) if thr is not None else locate_thrs):
        hits = []
        for img in frames:
            blobs = pupil_candidates(img, locate_thr)
            if blobs:
                hits.append(max(blobs, key=lambda b: b[0] * b[3]))
        if len(hits) >= min_hits:
            h = np.array(hits)
            r_med = np.sqrt(np.median(h[:, 0]) / np.pi)
            near = np.hypot(h[:, 1] - np.median(h[:, 1]), h[:, 2] - np.median(h[:, 2])) <= 2 * r_med
            hits = [hh for hh, k in zip(hits, near) if k]
        if len(hits) >= min_hits:
            break
    if len(hits) < min_hits:
        raise RuntimeError(f'round bright blob in only {len(hits)}/{n_samples} sampled frames (thresholds '
                           f'{locate_thrs if thr is None else thr}); is the laser glow visible?')
    h = np.array(hits)
    cx, cy, r = np.median(h[:, 1]), np.median(h[:, 2]), np.sqrt(np.percentile(h[:, 0], 95) / np.pi)
    half = int(max(margin * r, 80))
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, width)), int(min(cy + half, height))
    roi = {'x0': x0 - x0 % 2, 'y0': y0 - y0 % 2, 'w': (x1 - x0) // 2 * 2, 'h': (y1 - y0) // 2 * 2,
           'cx': cx, 'cy': cy, 'r': r, 'n_sampled_hits': len(hits), 'locate_threshold': locate_thr}
    if thr is None:
        thr, stats = auto_threshold(frames, cx, cy, r)
        roi.update(stats)
    roi['threshold'] = int(thr)
    return roi


def auto_threshold(frames, cx, cy, r, max_thr=220, min_contrast=40, margin=5, pct=5):
    """Tracking threshold from the sampled frames: per frame, the median brightness of a disc of radius
    r/2 at the pupil centre (pupil) and of an annulus 1.3-1.8 r (iris). Frames where the pupil is at
    least min_contrast brighter than the iris count as glowing; the threshold is the pct-th percentile
    of their pupil brightness minus margin, so nearly every glowing frame passes, capped at max_thr (the
    value tuned on sub-001 holo-001) and kept >= iris + min_contrast so the iris never passes."""
    H, W = frames[0].shape
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(xx - cx, yy - cy)
    disc, ring = d <= r / 2, (d >= 1.3 * r) & (d <= 1.8 * r)
    pupil = np.array([np.median(f[disc]) for f in frames])
    iris = np.array([np.median(f[ring]) for f in frames])
    glow = pupil - iris >= min_contrast
    if not glow.any():
        return max_thr, {'auto_n_glow': 0}
    floor = np.median(iris[glow]) + min_contrast
    thr = int(np.clip(np.percentile(pupil[glow], pct) - margin, floor, max_thr))
    return thr, {'auto_n_glow': int(glow.sum()), 'auto_pupil_p5': float(np.percentile(pupil[glow], pct)),
                 'auto_iris_median': float(np.median(iris[glow]))}


def disc_ring_means(img, cx, cy, r, disc_frac=0.6, ring=(1.3, 1.8)):
    """Mean brightness of the central disc (disc_frac * r) of the pupil and of the iris annulus."""
    R = ring[1] * r
    y0, y1 = int(max(cy - R, 0)), int(min(cy + R + 1, img.shape[0]))
    x0, x1 = int(max(cx - R, 0)), int(min(cx + R + 1, img.shape[1]))
    sub = img[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    disc, ann = d <= disc_frac * r, (d >= ring[0] * r) & (d <= R)
    return (sub[disc].mean() if disc.any() else np.nan), (sub[ann].mean() if ann.any() else np.nan)


def track(path, roi, thr=220, max_frames=None, max_jump_px=40, chunk=2000):
    """Per frame: area, diameter, centre of the pupil blob (NaN when none), crop mean brightness, number
    of pixels >= thr, and the pupil's own brightness: pupil_mean (central disc, 0.6 x the blob radius;
    the readout of the laser glow, which crop_mean dilutes with the dark surround) and iris_mean
    (annulus 1.3-1.8 r). When no blob is found pupil_mean / iris_mean are measured at the last known
    position with the median radius so far, so frames where the glow drops below threshold (e.g. a
    failed laser) still get a brightness value."""
    w, h = roi['w'], roi['h']
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f"crop={w}:{h}:{roi['x0']}:{roi['y0']}",
           '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    if max_frames:
        cmd[5:5] = ['-frames:v', str(max_frames)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * chunk)
    res = {k: [] for k in ('area_px', 'cx', 'cy', 'circ', 'crop_mean', 'n_bright', 'pupil_mean', 'iris_mean')}
    prev = np.array([roi['cx'] - roi['x0'], roi['cy'] - roi['y0']])
    r_last = roi['r']
    n = 0
    while True:
        buf = proc.stdout.read(w * h)
        if len(buf) < w * h:
            break
        img = np.frombuffer(buf, np.uint8).reshape(h, w)
        blobs = round_blobs(img, thr)
        near = [b for b in blobs if np.hypot(b[1] - prev[0], b[2] - prev[1]) < max_jump_px + np.sqrt(b[0] / np.pi)]
        if near:
            a, x, y, c = max(near, key=lambda b: b[0])
            prev = np.array([x, y])
            r_last = 0.9 * r_last + 0.1 * np.sqrt(a / np.pi)
        else:
            a = x = y = c = np.nan
        pm, im = disc_ring_means(img, prev[0], prev[1], r_last)
        res['pupil_mean'].append(pm)
        res['iris_mean'].append(im)
        res['area_px'].append(a)
        res['cx'].append(x + roi['x0'])
        res['cy'].append(y + roi['y0'])
        res['circ'].append(c)
        res['crop_mean'].append(img.mean())
        res['n_bright'].append(int((img >= thr).sum()))
        n += 1
        if n % 10000 == 0:
            print(f'  {n} frames', flush=True)
    proc.wait()
    out = {k: np.asarray(v, float) for k, v in res.items()}
    out['diameter_px'] = 2 * np.sqrt(out['area_px'] / np.pi)
    out['ok'] = np.isfinite(out['area_px'])
    return out


def glow_anchors(ok, min_run=200):
    """First and last frame of the glowing period: start / end of the first / last run of >= min_run
    consecutive detected frames (ignores isolated detections before / after imaging)."""
    x = np.r_[0, ok.astype(int), 0]
    starts, ends = np.flatnonzero(np.diff(x) == 1), np.flatnonzero(np.diff(x) == -1) - 1
    long = (ends - starts + 1) >= min_run
    if not long.any():
        longest = int((ends - starts + 1).max()) if len(starts) else 0
        raise RuntimeError(f'no run of >= {min_run} consecutive frames with a detected pupil (detected in '
                           f'{100 * ok.mean():.1f}% of frames, longest run {longest}), so the video cannot be '
                           f'anchored to the imaging frames. The glow is probably dimmer than the threshold: '
                           f'retrack with a lower --threshold (check pupil_<camera>_raw.npz n_bright / crop_mean).')
    return int(starts[long][0]), int(ends[long][-1])


def align(res, alignment):
    ft = alignment['frame_times']
    k0, k1 = glow_anchors(res['ok'])
    slope = (ft[-1] - ft[0]) / (k1 - k0)
    t = ft[0] + (np.arange(len(res['ok'])) - k0) * slope
    return t, {'k_on': k0, 'k_off': k1, 'frame_period_s': slope, 'rate_hz': 1 / slope}


def stim_check(t, crop_mean, onsets, window=(-1, 2)):
    """Mean eye-crop brightness around the photostim train onsets under the timing t."""
    dt = np.median(np.diff(t))
    lags = np.arange(int(window[0] / dt), int(window[1] / dt) + 1)
    idx = np.searchsorted(t, onsets)[:, None] + lags[None]
    ok = (idx >= 0) & (idx < len(t))
    m = np.where(ok, crop_mean[np.clip(idx, 0, len(t) - 1)], np.nan)
    m = m - np.nanmean(m[:, lags < 0], 1, keepdims=True)
    return lags * dt, np.nanmean(m, 0)


def _highpass(x, t, win_s=5.0):
    from scipy.ndimage import uniform_filter1d
    return x - uniform_filter1d(x, max(int(win_s / np.median(np.diff(t))), 3))


def train_lag(t, bright_hp, onsets, lags=np.arange(-1.5, 1.5001, 0.02), train_s=0.475):
    """Lag L (s) maximising the mean high-passed eye brightness during the trains when they are placed at
    onset + L on the video's time axis: the video time is late by L. Returns (L, contrast)."""
    samp = np.linspace(0, train_s, 9)
    vals = []
    for L in lags:
        idx = np.searchsorted(t, (onsets[:, None] + L + samp[None]).ravel())
        idx = idx[(idx > 0) & (idx < len(t))]
        vals.append(bright_hp[idx].mean())
    vals = np.array(vals)
    return lags[np.argmax(vals)], vals.max() - np.median(vals)


def window_lags(t, crop_mean, onsets, win=52, step=26):
    bh = _highpass(crop_mean, t)
    rows = []
    for i in range(0, len(onsets) - win + 1, step):
        L, c = train_lag(t, bh, onsets[i:i + win])
        rows.append((np.median(onsets[i:i + win]), L, c))
    return np.array(rows)                                     # centre time, lag, contrast


def refine_timing(t, crop_mean, onsets, win=52, step=26, min_rel_contrast=0.25):
    """Correct the linear frame -> time map with the photostim trains, which brighten the eye: lag per
    window of `win` trains (half-overlapping), running median over 3 windows, interpolated in time
    (constant beyond the first / last window) and subtracted. Windows whose contrast is below
    min_rel_contrast x the median contrast are left out of the interpolation: without eye brightening
    (photostim laser not reaching the eye, sub-001 holo-002 ~33-56 min, contrast 0.3-1 vs ~6) the
    argmax lag is noise (+-1 s there) and was applied as a timing shift. Windows that are only partly
    affected keep a valid lag (holo-002: contrast 1.5-2.9 with lags on the drift); a cutoff of 0.5
    dropped them and the 3-window median then shifted the short working stretches inside the failure
    by ~0.2 s, enough to halve their train-locked brightening. Returns (t_corrected, before,
    after) with before / after the window lags (centre time, lag, contrast) under each timing."""
    from scipy.ndimage import median_filter
    before = window_lags(t, crop_mean, onsets, win, step)
    good = before[:, 2] >= min_rel_contrast * np.median(before[:, 2])
    lag_s = median_filter(before[good, 1], 3, mode='nearest')
    t_corr = t - np.interp(t, before[good, 0], lag_s)
    after = window_lags(t_corr, crop_mean, onsets, win, step)
    return t_corr, before, after


def clean(res, min_circ=0.85, mad_k=5, win_frames=17):
    """Valid pupil frames: detected, circularity >= min_circ and diameter within mad_k MADs of its ~1 s
    running median (drops blinks and partly occluded frames)."""
    from scipy.ndimage import median_filter
    d = res['diameter_px'].copy()
    ok = res['ok'] & (np.nan_to_num(res['circ']) >= min_circ)
    fill = np.where(ok, d, np.nanmedian(d[ok]))
    med = median_filter(fill, win_frames, mode='nearest')
    dev = np.abs(d - med)
    mad = np.nanmedian(dev[ok])
    return ok & (dev <= mad_k * 1.4826 * mad)


def plot_qc(res, t, ok, info, alignment, frame_img, roi, stim_lin, stim, before, after, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    ax = axes[0, 0]
    if frame_img is not None:
        ax.imshow(frame_img, cmap='gray')
    ax.add_patch(plt.Rectangle((roi['x0'], roi['y0']), roi['w'], roi['h'], fill=False, color='w', lw=1))
    ax.plot(res['cx'][ok][::50], res['cy'][ok][::50], '.', ms=1, color=holo.ROLE_COLOURS['matched'])
    ax.set_title('Camera frame, crop (box), pupil centres (dots)', fontsize=9)
    ax.set_axis_off()
    ax = axes[0, 1]
    ax.plot(t[ok] / 60, res['diameter_px'][ok], lw=0.2, color=holo.ROLE_COLOURS['projected'])
    ft = alignment['frame_times']
    ax.axvspan(ft[0] / 60, ft[-1] / 60, color=holo.ROLE_COLOURS['other'], alpha=0.3, lw=0, label='imaging')
    ax.set_xlabel('time (min, vDAQ clock, corrected)')
    ax.set_ylabel('pupil diameter (px)')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{100 * res['ok'].mean():.1f}% frames detected, {100 * ok.mean():.1f}% valid after cleaning; "
                 f"{info['rate_hz']:.2f} Hz", fontsize=9)
    ax = axes[0, 2]
    ax.plot(before[:, 0] / 60, before[:, 1], 'o-', ms=3, color=holo.ROLE_COLOURS['extra'], label='linear map (glow anchors)')
    ax.plot(after[:, 0] / 60, after[:, 1], 'o-', ms=3, color=holo.ROLE_COLOURS['matched'], label='after correction')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('time (min)')
    ax.set_ylabel('lag of eye brightening vs trains (s)')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('timing per window of 52 trains', fontsize=9)
    ax = axes[1, 0]
    ax.hist(res['diameter_px'][ok], bins=80, color=holo.ROLE_COLOURS['projected'])
    ax.set_xlabel('pupil diameter (px), valid frames')
    ax.set_ylabel('frames')
    ax = axes[1, 1]
    ax.hist(res['circ'][res['ok']], bins=60, color='0.5')
    ax.axvline(0.85, color='k', ls='--', lw=0.8)
    ax.set_xlabel('blob circularity (dashed: cleaning cut)')
    ax = axes[1, 2]
    ax.plot(*stim_lin, color=holo.ROLE_COLOURS['extra'], label='linear map')
    ax.plot(*stim, color=holo.ROLE_COLOURS['matched'], label='corrected')
    ax.axvline(0, color='k', lw=0.8)
    ax.axvspan(0, 0.475, color=holo.ROLE_COLOURS['other'], alpha=0.4, lw=0)
    ax.set_xlabel('time from photostim train onset (s)')
    ax.set_ylabel('eye-crop brightness change')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('eye brightness around the 1040 trains', fontsize=9)
    for a_ in axes.flat[1:]:
        a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    return fig


def trial_bumps(x, t, onsets, baseline=(-1, 0), window=(0.05, 0.45)):
    """Per train: mean of x in onset + window minus mean in onset + baseline (x sampled at times t)."""
    i0b, i1b = np.searchsorted(t, onsets + baseline[0]), np.searchsorted(t, onsets + baseline[1])
    i0w, i1w = np.searchsorted(t, onsets + window[0]), np.searchsorted(t, onsets + window[1])
    out = np.full(len(onsets), np.nan)
    for k in range(len(onsets)):
        if i1b[k] > i0b[k] and i1w[k] > i0w[k]:
            out[k] = np.nanmean(x[i0w[k]:i1w[k]]) - np.nanmean(x[i0b[k]:i1b[k]])
    return out


def classify_laser(bump, smooth=7, rel_thr=0.3, min_off_run=5):
    """laser_on per trial from the train-locked eye brightening (bump). Reference = 75th percentile of
    bump (assumes the laser worked in most trials); a trial is off when the running median over `smooth`
    trials is below rel_thr x reference. Off runs shorter than min_off_run trials are set back to on
    (single dim trials and blinks are not failures). Each off block's edges are then moved, by at most
    smooth // 2 trials, through contiguous trials whose own value disagrees with the block, so edges are
    exact (the running median shifts them) while an isolated bright trial a few trials inside a block
    does not split it."""
    import pandas as pd
    thr = rel_thr * np.nanpercentile(bump, 75)
    sm = pd.Series(bump).rolling(smooth, center=True, min_periods=1).median().values
    on = sm >= thr
    x = np.r_[1, on.astype(int), 1]
    starts, ends = np.flatnonzero(np.diff(x) == -1), np.flatnonzero(np.diff(x) == 1)
    single = np.nan_to_num(bump, nan=thr) >= thr
    h, n = smooth // 2, len(on)
    out = np.ones(n, bool)
    for s, e in zip(starts, ends):                    # off block [s, e)
        if e - s < min_off_run:
            continue
        s0, e0 = s, e
        while s < e and s - s0 < h and single[s]:     # leading trials that were on: shrink
            s += 1
        while s > 0 and s0 - s < h and not single[s - 1]:  # preceding trials that were off: grow
            s -= 1
        while e > s and e0 - e < h and single[e - 1]:
            e -= 1
        while e < n and e - e0 < h and not single[e]:
            e += 1
        out[s:e] = False
    return out, thr


def _blocks(mask):
    """[(first, last)] index runs where mask is True."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2])]


def source_tag_of(paths):
    """Source session tag from the holo session's roi_match_<source>.csv (exactly one expected)."""
    hits = sorted(paths['output'].glob('roi_match_*.csv'))
    if len(hits) != 1:
        raise FileNotFoundError(f"need exactly one roi_match_<source>.csv in {paths['output']} to confirm laser-off "
                                f"blocks, found {[h.name for h in hits]}; pass source_tag")
    return hits[0].stem[len('roi_match_'):]


def confirm_blocks(df, mouse, holo_tag, source_tag, project_root, holo_suffix, min_rel_trials=3, rel_frac=0.6,
                   min_outside=5, alpha=0.01):
    """Test each eye-based candidate block (laser_on_eye False) against the targets' own responses.

    Target responses are computed on ALL trials (load_holo_session(exclude_laser_off=False),
    holo.target_responses: success = amplitude > 95th percentile of the cell's null). Reliable targets:
    >= rel_frac successful among their trials outside every candidate block (and >= min_outside such
    trials). For a block, k successes in its n trials of reliable targets are compared with p0 = the
    mean outside success rate of those same targets (one-sided binomial, 'less'); the block is confirmed
    as laser off when p < alpha. Blocks with fewer than min_rel_trials reliable-target trials cannot be
    tested and stay laser on (reported as untestable).

    Why: the eye readout alone gave false blocks in sub-001 holo-001 (saturated pupil glow, the iris
    ring brightens when the pupil constricts quickly; 54 flagged trials with target success 39.6%, the
    same as elsewhere), while the three holo-002 blocks were real failures (2% success). Using the
    neural outcome only to accept or reject blocks the eye already proposed, and only for a drop to far
    below the reliable targets' own rate, keeps the exclusion from selecting on response size."""
    import pandas as pd
    session = holo.load_holo_session(mouse, holo_tag, source_tag, project_root, holo_suffix,
                                     exclude_laser_off=False)
    _, tr = holo.target_responses(session, (-2, 6), (-2, 0), (0.5, 2), return_trials=True)
    tr = tr.dropna(subset=['amp']).merge(df[['trial', 'block']], on='trial')
    outside = tr[tr.block < 0]
    g = outside.groupby('source_roi').success
    rate = g.mean()[(g.size() >= min_outside) & (g.mean() >= rel_frac)]
    rows = []
    for b in sorted(df.block[df.block >= 0].unique()):
        s = tr[(tr.block == b) & tr.source_roi.isin(rate.index)]
        trials = df.trial[df.block == b]
        row = {'block': int(b), 'first_trial': int(trials.min()), 'last_trial': int(trials.max()),
               'n_trials': len(trials), 'n_reliable_trials': len(s), 'k_success': int(s.success.sum()),
               'p0': float(s.source_roi.map(rate).mean()) if len(s) else np.nan, 'p': np.nan}
        if len(s) >= min_rel_trials:
            row['p'] = stats.binomtest(row['k_success'], len(s), row['p0'], alternative='less').pvalue
        row['status'] = ('untestable' if np.isnan(row['p']) else 'confirmed' if row['p'] < alpha else 'rejected')
        rows.append(row)
    return pd.DataFrame(rows, columns=['block', 'first_trial', 'last_trial', 'n_trials', 'n_reliable_trials',
                                       'k_success', 'p0', 'p', 'status']), len(rate)


def laser_check(paths, res, t, onsets, session_args, camera='Camera2'):
    """Did the photostim laser fire in each trial? There is no log of the laser reaching the brain (the
    SatsumaGate TTL fires either way, behav ai4 shows only a train-locked pickup of ~1 mV that does not
    follow the eye), but its light brightens the eye during every train (also in blank trials).

    1. Eye: per trial, brightening of the iris annulus (iris_bump, the readout; robust to blinks), of
       the pupil disc (pupil_bump) and of the eye crop (crop_bump), train (0.05-0.45 s) minus the 1 s
       before, on the corrected video time. classify_laser -> laser_on_eye and candidate blocks.
    2. Targets: each candidate block is confirmed or rejected with the targets' own responses
       (confirm_blocks). laser_on is False only in confirmed blocks.

    sub-001 holo-002: iris brightening median +7.5 in working trials and -0.3 in three blocks (trials
    382-420, 427-484, 509-652, 32.9-55.8 min, 241 trials incl. 4 blanks), where the targets' success
    rate dropped to chance (2.2% vs 32.5%): all confirmed. sub-001 holo-001: 7 candidate blocks (54
    trials) from a disturbed iris readout, with normal target success: rejected.

    session_args: (mouse, holo_tag, project_root, holo_suffix, source_tag or None = from roi_match).
    Writes <output>/laser_check.csv (trial, onset_time, iris_bump, pupil_bump, crop_bump, laser_on_eye,
    block (-1 none), laser_on), which load_stim_table merges into the trial table and load_holo_session
    uses to drop laser-off trials; <output>/laser_check_blocks.csv (one row per candidate block with the
    test); plot laser_check.png in the analysis folder."""
    import pandas as pd
    mouse, holo_tag, project_root, holo_suffix, source_tag = session_args
    iris = trial_bumps(res['iris_mean'], t, onsets)
    on_eye, thr = classify_laser(iris)
    block = np.full(len(onsets), -1)
    for i, (s, e) in enumerate(_blocks(~on_eye)):
        block[s:e + 1] = i
    df = pd.DataFrame({'trial': np.arange(len(onsets)), 'onset_time': onsets, 'iris_bump': iris,
                       'pupil_bump': trial_bumps(res['pupil_mean'], t, onsets),
                       'crop_bump': trial_bumps(res['crop_mean'], t, onsets), 'laser_on_eye': on_eye,
                       'block': block, 'laser_on': True})
    df.to_csv(paths['output'] / 'laser_check.csv', index=False)     # candidates only, while confirming
    print(f'  laser check, eye: {int((~on_eye).sum())}/{len(on_eye)} trials without eye brightening (iris '
          f'threshold {thr:.2f}); candidate blocks (trials) {_blocks(~on_eye)}')
    if (~on_eye).any():
        source_tag = source_tag or source_tag_of(paths)
        tab, n_rel = confirm_blocks(df, mouse, holo_tag, source_tag, project_root, holo_suffix)
        confirmed = tab.block[tab.status == 'confirmed'].values
        df['laser_on'] = ~df.block.isin(confirmed)
        print(f'  laser check, targets ({n_rel} reliable targets):')
        for r in tab.itertuples():
            print(f'    trials {r.first_trial}-{r.last_trial}: {r.k_success}/{r.n_reliable_trials} successes of '
                  f'reliable targets (expected {r.p0:.2f}), p={r.p:.2g} -> {r.status}')
    else:
        tab = pd.DataFrame(columns=['block', 'first_trial', 'last_trial', 'n_trials', 'n_reliable_trials',
                                    'k_success', 'p0', 'p', 'status'])
    tab.to_csv(paths['output'] / 'laser_check_blocks.csv', index=False)
    df.to_csv(paths['output'] / 'laser_check.csv', index=False)
    on = df.laser_on.values
    print(f'  laser off: {int((~on).sum())} trials, blocks {_blocks(~on)}')

    fig, axes = plt.subplots(1, 2, figsize=(17, 4), gridspec_kw={'width_ratios': [3, 1]})
    ax = axes[0]
    m = onsets / 60
    rejected = ~on_eye & on
    groups = ((on & on_eye, holo.ROLE_COLOURS['matched'], 'laser on'),
              (rejected, holo.ROLE_COLOURS['other'], 'no eye flash, but targets responded (kept)'),
              (~on, holo.ROLE_COLOURS['extra'], 'laser off (confirmed by targets)'))
    for sel, col, lab in groups:
        ax.plot(m[sel], iris[sel], '.', ms=3 if lab == 'laser on' else 5, color=col, label=f'{lab} (n={sel.sum()})')
    ax.axhline(thr, color='k', ls='--', lw=0.8)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('train onset (min)')
    ax.set_ylabel('iris brightening, train - 1 s before')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f'{int((~on).sum())} laser-off trials, blocks {_blocks(~on)}; '
                 f'{int(rejected.sum())} eye candidates rejected by the targets', fontsize=9)
    ax = axes[1]
    lags = np.arange(-1, 2, 0.05)
    for sel, col, lab in groups:
        if sel.any():
            tr = np.array([np.interp(o + lags, t, res['iris_mean']) for o in onsets[sel]])
            tr -= tr[:, lags < 0].mean(1, keepdims=True)
            ax.plot(lags, np.nanmean(tr, 0), color=col, label=f'n={sel.sum()}')
    ax.axvspan(0, 0.475, color=holo.ROLE_COLOURS['other'], alpha=0.4, lw=0)
    ax.set_xlabel('time from train onset (s)')
    ax.set_ylabel('iris brightness change')
    ax.legend(frameon=False, fontsize=8)
    for a_ in axes:
        a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(paths['analysis'] / 'laser_check.png', dpi=130)
    plt.close(fig)
    return df


RAW_KEYS = ('area_px', 'cx', 'cy', 'circ', 'crop_mean', 'n_bright', 'diameter_px', 'ok')
OPTIONAL_RAW_KEYS = ('pupil_mean', 'iris_mean')                 # absent in raw files tracked before they existed


def postprocess(paths, camera='Camera2', frame_img=None, session_args=None):
    """Timing (glow anchors, then train-based correction), cleaning and resampling to imaging frames,
    from pupil_<camera>_raw.npz (written by run), then the laser check (session_args: see laser_check)."""
    out_dir = paths['output'] / 'pupil'
    raw = np.load(out_dir / f'pupil_{camera}_raw.npz')
    res = {k: raw[k] for k in RAW_KEYS + OPTIONAL_RAW_KEYS if k in raw.files}
    roi = {k[4:]: raw[k].item() for k in raw.files if k.startswith('roi_')}
    a = np.load(paths['output'] / 'holo_alignment.npz')
    on = a['trial_onset_time']
    t_lin, info = align(res, a)
    t, before, after = refine_timing(t_lin, res['crop_mean'], on)
    ok = clean(res)
    ft = a['frame_times']
    use = ok & (t >= ft[0] - 1) & (t <= ft[-1] + 1)
    diam_frames = np.interp(ft, t[use], res['diameter_px'][use])
    gap = np.diff(t[use]).max() if use.sum() > 1 else np.nan
    np.savez_compressed(out_dir / f'pupil_{camera}.npz', time=t, time_linear=t_lin, valid=ok,
                        diameter_frames=diam_frames.astype(np.float32), lag_before=before, lag_after=after,
                        threshold=raw['threshold'], **res, **{f'roi_{k}': v for k, v in roi.items()},
                        **{f'align_{k}': v for k, v in info.items()})
    fig = plot_qc(res, t, ok, info, a, frame_img, roi, stim_check(t_lin, res['crop_mean'], on),
                  stim_check(t, res['crop_mean'], on), before, after, paths['analysis'] / f'pupil_{camera}_qc.png')
    plt.close(fig)
    print(f"  pupil detected in {100 * res['ok'].mean():.1f}% of frames, valid {100 * ok.mean():.1f}%; diameter median "
          f"{np.nanmedian(res['diameter_px'][ok]):.1f} px (IQR {np.nanpercentile(res['diameter_px'][ok], 25):.1f}-"
          f"{np.nanpercentile(res['diameter_px'][ok], 75):.1f}); longest gap {gap:.2f} s")
    print(f"  timing: glow frames {info['k_on']}-{info['k_off']} -> {info['rate_hz']:.3f} Hz; train lag per window "
          f"{before[:, 1].min():+.2f}..{before[:, 1].max():+.2f} s before, {after[:, 1].min():+.2f}..{after[:, 1].max():+.2f} s "
          f"after correction (median contrast {np.median(after[:, 2]):.2f})")
    if 'iris_mean' in res:
        laser_check(paths, res, t, on, session_args, camera)
    else:
        print('  no iris_mean in the raw file (tracked before it existed): retrack for the laser check')
    print(f'Saved {out_dir}/pupil_{camera}.npz and pupil_{camera}_qc.png')
    return res, t, ok


def run(mouse, holo_tag, project_root=hio.PROJECT_ROOT, holo_suffix='SR', camera='Camera2', thr=None,
        max_frames=None, retrack=True, source_tag=None):
    paths = hio.session_paths(mouse, holo_tag, project_root, holo_suffix)
    path = video_path(paths['raw_behav'], camera)
    width, height, n_frames = probe(path)
    duration = n_frames / 60.0                        # nominal header rate, only used to pick sample frames
    out_dir = paths['output'] / 'pupil'
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f'pupil_{camera}_raw.npz'
    if retrack or not raw_path.exists():
        print(f'{path.name}: {width}x{height}, {n_frames} frames')
        roi = find_roi(path, width, height, duration, thr)
        thr = roi['threshold']
        print(f"  ROI x {roi['x0']}-{roi['x0'] + roi['w']}, y {roi['y0']}-{roi['y0'] + roi['h']}, pupil radius "
              f"~{roi['r']:.0f} px ({roi['n_sampled_hits']}/40 sampled frames with a blob)")
        if 'auto_n_glow' in roi:
            print(f"  threshold {thr} (auto: {roi['auto_n_glow']} glowing sampled frames, pupil p5 "
                  f"{roi.get('auto_pupil_p5', np.nan):.0f}, iris {roi.get('auto_iris_median', np.nan):.0f})")
        else:
            print(f'  threshold {thr} (given)')
        res = track(path, roi, thr, max_frames)
        np.savez_compressed(raw_path, threshold=thr, **res, **{f'roi_{k}': v for k, v in roi.items()})
    return postprocess(paths, camera, grab(path, duration / 2, width, height),
                       (mouse, holo_tag, project_root, holo_suffix, source_tag))


def _cli():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mouse')
    p.add_argument('holo_tag')
    p.add_argument('--project-root', default=str(hio.PROJECT_ROOT))
    p.add_argument('--holo-suffix', default='SR')
    p.add_argument('--camera', default='Camera2')
    p.add_argument('--threshold', type=int, default=None,
                   help='pupil brightness threshold; default: set per session from sampled frames (<= 220)')
    p.add_argument('--max-frames', type=int, default=None)
    p.add_argument('--no-retrack', action='store_true', help='reuse pupil_<camera>_raw.npz, redo timing/cleaning only')
    p.add_argument('--source-tag', default=None, help='source session (default: from roi_match_<source>.csv)')
    a = p.parse_args()
    run(a.mouse, a.holo_tag, ceph_path(a.project_root), a.holo_suffix, a.camera, a.threshold, a.max_frames,
        retrack=not a.no_retrack, source_tag=a.source_tag)


if __name__ == '__main__':
    _cli()

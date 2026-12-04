"""Recover Bonsai behaviour sessions whose timestamps froze because the NIDAQ analog acquisition stopped.

Why this module exists
----------------------
Bonsai stamps every logged stream with the time of the latest NIDAQ analog buffer. On
sub-006 ses-seq8-001 (GoalProgress, 2026-11-24) the analog task delivered 46 buffers (1.02 s) and
stopped, while the VR, lick detector, encoder and cameras kept running for ~41 min. All streams were
written in full, but every row after the first second carries t = 1.0228 s.
parse_bonsai_functions.load_data detects this (check_stream_integrity) and raises FrozenClockError.
This module rebuilds a dataframe with the same columns and index type as load_data from the *order*
of rows instead of their timestamps, so the Cohort3_daily_summary functions run on it unchanged. It is a
separate add-on module so load_data itself stays untouched for healthy sessions.

How timing is reconstructed
---------------------------
1. Session duration T = camera-face rows / CAMERA_ROWS_PER_S. The camera CSV row rate is hardware
   driven and was 100.916 rows/s (SD ~0.001) in 36 healthy sub-006 sessions (seq4-seq7). The lick
   (19.75 rows/s, SD 0.02) and position (63.7 rows/s) row rates give independent estimates that
   are reported as a cross-check. All streams start and end together in healthy sessions.
2. Position/treadmill and lick rows are spread uniformly over [t0, t0 + T] by row index. In healthy
   sessions this is never more than ~0.23 s (position) / 0.15 s (licks) from the true timestamps.
3. Landmark rows (and their odour 'release' events) are logged when the animal enters the landmark,
   i.e. when Value.Length reaches Position - Size/2 (measured: -2.9 for Size 6). Each landmark row is
   placed at that crossing on the reconstructed position trace. Release events are matched to
   landmarks in order by odour; 'prepare'/'flush' rows are interpolated by row index between releases.
4. Rewards carry no position, but in healthy sessions every TrialLickedReward coincides with a lick
   onset inside the goal that is next in the sequence (strict A->B->C->A cycling), made while the
   5-row mean treadmill speed is below velocityThreshold (see _goal_visit_candidates). Replaying that
   rule step by step on reconstructed timing derails: one missed borderline reward shifts every later
   one. Instead each goal visit gets a probability of being rewardable, and _assign_rewards picks the
   most likely set of visits that follows the goal cycle and matches the reward count in the CSV.

Validation (validate_on_healthy_session, sub-006 seq7-008/-009/-010, true vs row-order timing)
----------------------------------------------------------------------------------------------
- duration within 1 s; reward count exact; rewarded landmark visits 85-99% identical
- licked/not-licked per landmark 96-98% identical; hit rate within 0.02, FA within 0.005, d' within 0.08
- per-transition sequence fractions (calc_stable_seq_fraction_new) are NOT reliable: they differ by
  up to 0.16 (overall performance by up to 0.06), because each is a ratio over ~20-40 rewarded visits
  and depends on which landmark is licked next. Treat them as indicative only for recovered sessions.

What it cannot recover
----------------------
- Anything from the analog stream (barcode, photodiodes, analog licks/rewards): 'Buffer' is NaN, so
  the session cannot be aligned to imaging.
- Absolute timing errors of ~0.1-0.2 s remain; position-based metrics (licks per landmark, hit/FA,
  transitions) are affected much less than time-based ones (lick latencies, speed profiles in time).
- ManualReward rows are dropped (load_data excludes them anyway).

The result carries sess_dataframe.attrs['data_quality'] (the load_data QC dict) and
sess_dataframe.attrs['reconstruction'] (duration estimates, matching counts, warnings).
Use validate_on_healthy_session() to check the reconstruction against true timestamps.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import aeon.io.api as aeon

from preprocessing import parse_bonsai_functions as pbf

CAMERA_ROWS_PER_S = 100.916   # camera-face CSV rows per second, healthy sub-006 sessions
LICK_ROWS_PER_S = 19.75       # licks CSV rows per second
POSITION_ROWS_PER_S = 63.71   # current-position CSV rows per second
SPEED_WINDOW_ROWS = 5         # treadmill rows averaged for the reward speed criterion (rig speedBufferWindowSize = 5)

LM_COLUMNS = ["Seconds", "Count", "Size", "Texture", "Odour", "SequencePosition", "Position",
              "Visited", "RewDel", "IsGap", "Boundary"]
LM_COLUMNS_OLD = ["Seconds", "Size", "Texture", "Odour", "SequencePosition", "Position", "Visited", "Count"]


def _read(behav, stream, names=None):
    f = sorted(
        p for p in (Path(behav) / stream).glob("*.csv")
        if not p.name.startswith("._")
    )
    if not f:
        return None
    return pd.read_csv(f[0], header=0, names=names) if names else pd.read_csv(f[0])


def _strictly_increasing(t, eps=1e-6):
    """Nudge equal/decreasing times forward by eps so every stream has a unique, sorted index."""
    t = np.asarray(t, dtype=float).copy()
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + eps
    return t


def _uniform_times(n, t0, T):
    return t0 + np.arange(n) * (T / max(n - 1, 1))


def estimate_duration(behav):
    """Session duration from the row counts of rate-stable streams (camera first, licks as fallback)."""
    est = {}
    for stream, rate in [("camera-face", CAMERA_ROWS_PER_S), ("camera-pupil", CAMERA_ROWS_PER_S),
                         ("licks", LICK_ROWS_PER_S), ("current-position", POSITION_ROWS_PER_S)]:
        d = _read(behav, stream)
        if d is not None and len(d):
            est[stream] = len(d) / rate
    for stream in ["camera-face", "camera-pupil", "licks", "current-position"]:
        if stream in est:
            return est[stream], stream, est
    raise ValueError(f"No stream to estimate the session duration from in {behav}")


def _match_releases(release_odours, lm_odours, lookahead=2):
    """Index into the landmark list for each release event, matched in order by odour.

    A release whose odour is not among the next `lookahead` landmarks is treated as a repeat of the
    previous release (Bonsai occasionally logs a release twice) and gets the previous landmark."""
    out, p = [], 0
    for o in release_odours:
        hit = next((q for q in range(p, min(p + lookahead + 1, len(lm_odours))) if lm_odours[q] == o), None)
        if hit is None:
            out.append(max(p - 1, 0))
        else:
            out.append(hit)
            p = hit + 1
    return np.array(out, dtype=int)


def _goal_visit_candidates(lm, pos_t, pos_x, lick_t, lick_val, tread_t, tread_v, speed_threshold,
                           speed_window=SPEED_WINDOW_ROWS, speed_scale=0.05, edge_margin=1.0):
    """Per goal visit: probability that the rig would reward it if it were the expected goal, and the
    time the reward would happen.

    Rig rule fitted on healthy sessions (true timestamps, sub-006 seq7-009/-010): the reward is the first
    lick *onset* (False->True row) inside the goal zone (Position +/- Size/2, after landmark entry) at
    which the treadmill speed averaged over the last `speed_window` rows is below velocityThreshold.
    Replayed step by step on true timestamps this reproduces 113/113 and 123/123 rewards, ~94% on the
    same lick row. With reconstructed timing (~0.1-0.2 s error) borderline cases flip, so the rule is
    made soft: p = sigmoid((threshold - slowest onset speed) / speed_scale), with small floors when
    the only onsets are within `edge_margin` outside the zone or there are none."""
    onset = lick_val & ~np.r_[False, lick_val[:-1]]
    ot = lick_t[onset]
    ox = np.interp(ot, pos_t, pos_x)
    speed = pd.Series(tread_v).rolling(speed_window, min_periods=1).mean().to_numpy()
    os_ = np.interp(ot, tread_t, speed)
    goals = lm[lm['SequencePosition'] >= 0].reset_index(drop=True)
    p, t_rew = np.zeros(len(goals)), np.zeros(len(goals))
    for j, g in enumerate(goals.itertuples()):
        half = g.Size / 2
        after = ot >= g.t - 1e-9
        inz = after & (ox >= g.Position - half) & (ox < g.Position + half)
        near = after & (ox >= g.Position - half - edge_margin) & (ox < g.Position + half + edge_margin)
        # fallback reward time: where the animal is 1.5 units before the landmark centre (median reward x)
        t_rew[j] = np.interp(g.Position - 1.5, np.maximum.accumulate(pos_x), pos_t)
        if inz.any():
            ok = inz & (os_ < speed_threshold)
            t_rew[j] = ot[np.argmax(ok)] if ok.any() else ot[inz][np.argmin(os_[inz])]
            p[j] = 1 / (1 + np.exp(-(speed_threshold - os_[inz].min()) / speed_scale))
        elif near.any():
            p[j] = 0.05
        else:
            p[j] = 1e-4
    return goals, np.clip(p, 1e-4, 1 - 1e-4), t_rew


def _assign_rewards(goal_seq, p, n_rewards, n_goals):
    """Most likely set of rewarded goal visits given per-visit probabilities p, under the constraints
    that rewards cycle strictly through goals 0, 1, ..., n_goals-1, 0, ... and that there are exactly
    n_rewards of them (taken from the reward CSV; capped at the feasible maximum).
    Dynamic programming over (visit, rewards so far); a visit can be rewarded only if its goal is
    the expected one (= rewards so far mod n_goals), and a skipped expected visit costs log(1-p)."""
    m = len(goal_seq)
    lp, lq = np.log(p), np.log(1 - p)
    NEG = -np.inf
    f = np.full((m + 1, n_rewards + 1), NEG)
    f[0, 0] = 0.0
    took = np.zeros((m, n_rewards + 1), dtype=bool)
    for j in range(m):
        for k in range(min(j, n_rewards) + 1):
            if f[j, k] == NEG:
                continue
            if goal_seq[j] == k % n_goals:
                if k < n_rewards and f[j, k] + lp[j] > f[j + 1, k + 1]:
                    f[j + 1, k + 1] = f[j, k] + lp[j]
                    took[j, k + 1] = True
                stay = f[j, k] + lq[j]
            else:
                stay = f[j, k]
            if stay > f[j + 1, k]:
                f[j + 1, k] = stay
                took[j, k] = False
    k = max(kk for kk in range(n_rewards + 1) if f[m, kk] > NEG)
    chosen = np.zeros(m, dtype=bool)
    for j in range(m - 1, -1, -1):
        if took[j, k]:
            chosen[j] = True
            k -= 1
    return chosen


def load_data_frozen_clock(base_path, ses_settings, duration_s=None):
    """load_data replacement for sessions with frozen timestamps: same columns and index type, timing
    rebuilt from row order (see module docstring). duration_s overrides the camera-based estimate."""
    behav = Path(base_path) / "behav"
    qc = pbf.check_stream_integrity(base_path)
    rec = {'warnings': []}

    if duration_s is None:
        T, source, est = estimate_duration(behav)
    else:
        T, source, est = float(duration_s), 'user', {}
    rec.update(duration_s=T, duration_source=source, duration_estimates=est)
    if est:
        spread = (max(est.values()) - min(est.values())) / T
        rec['duration_spread'] = spread
        if spread > 0.01:
            rec['warnings'].append(f"duration estimates disagree by {100*spread:.1f}%: {est}")

    pos = _read(behav, "current-position")
    tread = _read(behav, "treadmill-speed")
    licks = _read(behav, "licks")
    events = _read(behav, "experiment-events")
    rewards = _read(behav, "reward")
    t0 = float(min(d['Seconds'].min() for d in [pos, tread, licks]))

    pos_t = _uniform_times(len(pos), t0, T)
    tread_t = _uniform_times(len(tread), t0, T)
    lick_t = _uniform_times(len(licks), t0, T)
    pos_x = pos['Value.Length'].to_numpy()
    pos_x_mono = np.maximum.accumulate(pos_x)

    # landmarks: same column handling and filtering as load_data
    has_lm = (behav / "current-landmark").exists()
    if has_lm:
        lm = _read(behav, "current-landmark", LM_COLUMNS)
        if lm['Odour'].dtype != object:
            lm = _read(behav, "current-landmark", LM_COLUMNS_OLD)
        lm = lm[lm['Visited'] == False].drop_duplicates(subset=['Position'], keep='first').reset_index(drop=True)
        entry_x = lm['Position'] - lm['Size'] / 2
        k = np.searchsorted(pos_x_mono, entry_x.to_numpy(), side='left')
        reached = k < len(pos_t)
        if (~reached).any():
            rec['warnings'].append(f"{(~reached).sum()} landmark rows never reached; dropped")
        lm = lm[reached].reset_index(drop=True)
        lm['t'] = _strictly_increasing(pos_t[k[reached]])
        rec['n_landmarks'] = len(lm)

    # events: anchor 'release' rows to landmark entries, interpolate the other rows by row index
    ev_t = np.full(len(events), np.nan)
    is_rel = events['Value'].str.startswith('release').to_numpy()
    if has_lm and is_rel.any():
        rel_odour = events.loc[is_rel, 'Value'].str.split(': ').str[1].to_numpy()
        m = _match_releases(rel_odour, lm['Odour'].to_numpy())
        ev_t[is_rel] = lm['t'].to_numpy()[m]
        rec['n_release'] = int(is_rel.sum())
        rec['n_release_repeats'] = int(is_rel.sum() - len(np.unique(m)))
        anchors = np.flatnonzero(is_rel)
        xp = np.r_[-1, anchors, len(events)]
        fp = np.r_[t0, ev_t[anchors], t0 + T]
        ev_t = np.interp(np.arange(len(events)), xp, fp)
    else:
        ev_t = _uniform_times(len(events), t0, T)
        rec['warnings'].append("no landmark stream: events spread uniformly by row index")
    ev_t = _strictly_increasing(ev_t)

    # rewards: re-derived from licks with the sequence rule
    n_rew_csv = int((rewards['Value'] != 'ManualReward').sum())
    rec['n_rewards_csv'] = n_rew_csv
    rec['n_manual_rewards_dropped'] = int((rewards['Value'] == 'ManualReward').sum())
    if has_lm:
        goals, p, t_cand = _goal_visit_candidates(
            lm, pos_t, pos_x, lick_t, licks['Value'].to_numpy().astype(bool), tread_t, tread['Value'].to_numpy(),
            ses_settings['velocityThreshold'])
        chosen = _assign_rewards(goals['SequencePosition'].to_numpy(), p, n_rew_csv, ses_settings['availableRewardPositions'])
        rew_t = np.sort(t_cand[chosen])
        rec['n_rewards_simulated'] = len(rew_t)
        rec['n_rewards_low_confidence'] = int((p[chosen] < 0.5).sum())
        if len(rew_t) != n_rew_csv:
            rec['warnings'].append(f"could only place {len(rew_t)} of {n_rew_csv} rewards in sequence order")
        if rec['n_rewards_low_confidence']:
            rec['warnings'].append(f"{rec['n_rewards_low_confidence']} rewards placed on goal visits with "
                                   "no clear slow in-zone lick onset (p < 0.5)")
    else:
        rew_t = np.array([])
        rec['warnings'].append("no landmark stream: rewards cannot be placed")
    rew_t = _strictly_increasing(rew_t)

    idx = lambda t: aeon.aeon(np.asarray(t, dtype=float))
    sess_data = {
        'Events': pd.Series(events['Value'].to_numpy(), index=idx(ev_t)),
        'Licks': pd.Series(licks['Value'].to_numpy(), index=idx(lick_t)),
        'Treadmill': pd.Series(tread['Value'].to_numpy(), index=idx(tread_t)),
        'Position': pd.Series(pos_x, index=idx(pos_t)),
        'Rewards': pd.Series(['TrialLickedReward'] * len(rew_t), index=idx(rew_t), dtype=object),
        'Buffer': pd.Series(dtype=float, index=idx([])),
    }
    if has_lm:
        lm_ix = idx(lm['t'])
        for col, src in [('LM_Count', 'Count'), ('LM_Texture', 'Texture'), ('LM_Odour', 'Odour'), ('LM_Position', 'Position')]:
            sess_data[col] = pd.Series(lm[src].to_numpy(), index=lm_ix)

    all_ix = sess_data['Events'].index
    for s in sess_data.values():
        all_ix = all_ix.union(s.index)
    sess_dataframe = pd.DataFrame(sess_data, index=all_ix.unique())
    sess_dataframe['Position'] = sess_dataframe['Position'].interpolate(limit_direction='both')
    sess_dataframe['Treadmill'] = sess_dataframe['Treadmill'].interpolate(limit_direction='both')
    with pd.option_context("future.no_silent_downcasting", True):
        sess_dataframe['Licks'] = sess_dataframe['Licks'].fillna(False).astype(bool)

    sess_dataframe.attrs['data_quality'] = qc
    sess_dataframe.attrs['reconstruction'] = rec
    print(f"RECONSTRUCTED TIMING [{Path(base_path).name}]: duration {T:.1f} s from {source} "
          f"(estimates: {', '.join(f'{k} {v:.1f}' for k, v in est.items())}); "
          f"rewards simulated {rec.get('n_rewards_simulated')} vs CSV {n_rew_csv}. No analog data: "
          "Buffer is NaN, no imaging alignment possible.")
    for w in rec['warnings']:
        print(f"RECONSTRUCTION WARNING: {w}")
    return sess_dataframe


def validate_on_healthy_session(base_path, ses_settings):
    """Run load_data (true timestamps) and load_data_frozen_clock (row order only) on a healthy session
    and compare the summary metrics used in Cohort3_daily_summary. Returns a dataframe true vs reconstructed."""
    out = {}
    true_ra = true_la = None
    for name, loader in [('true', lambda: pbf.load_data(base_path)),
                         ('reconstructed', lambda: load_data_frozen_clock(base_path, ses_settings))]:
        df = pbf.threshold_lick_speed(loader(), ses_settings['velocityThreshold'])
        hit, fa, dprime, lt, ld, la, ra = pbf.calc_hit_fa(df, ses_settings)
        perf, *per_tr = pbf.calc_stable_seq_fraction_new(df, ses_settings, test='transition')
        rew = df.index[df['Rewards'].notna()]
        r = dict(hit_rate=hit, fa_rate=fa, d_prime=dprime, n_targets_licked=int(lt.sum()),
                 n_distractors_licked=int(ld.sum()), n_lm_licked=int(la.sum()), n_lm_rewarded=int(ra.sum()),
                 n_rewards=len(rew), seq_performance=float(perf),
                 duration_s=(df.index[-1] - df.index[0]).total_seconds())
        for i, p in enumerate(per_tr):
            r[f'transition_{i}'] = float(p)
        if name == 'true':
            true_ra, true_la = ra, la
        elif len(ra) == len(true_ra):
            # same landmark list in both: per-landmark agreement of 'rewarded' and 'licked'
            r['rewarded_lm_recall'] = float((ra[true_ra == 1] == 1).mean())
            r['rewarded_lm_precision'] = float((true_ra[ra == 1] == 1).mean()) if ra.sum() else np.nan
            r['licked_lm_agreement'] = float((la == true_la).mean())
        out[name] = r
    return pd.DataFrame(out)

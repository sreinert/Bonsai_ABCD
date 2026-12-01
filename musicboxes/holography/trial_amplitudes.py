"""Per-trial response amplitude of every unit, and how far each target trial was from the success cut-off.

Add-on to followers.py (Dec 2026, for holo_collate / holography_collated.ipynb). followers.py stores
per pair only the summary over a target's successful and failed trials (follower_pairs.csv), so a
population analysis restricted to a different set of trials, e.g. only the clearly failed trials, cannot
be built from its outputs. This script saves the matrix those summaries come from, so that any trial
subset can be re-summarised later without touching the imaging data again. It is a separate module, not
an edit of followers.py, so that the follower results already computed stay exactly as they are.

Why: a 'failed' trial is one whose target response did not exceed the 95th percentile of the target's
null. Many failed trials sit just below that cut-off; the target may still have fired a little and
influenced the population, so failed trials as a whole are not a clean 'stimulated but target silent'
control. The percentile saved here (target_pct) lets the collation keep only failed trials far below the
cut-off (e.g. target_pct < 0.5: the target's response was no larger than its median response on trials in
which it was not stimulated).

Identical choices to followers.py / holo_functions.target_responses, so the numbers match theirs:
- Session: load_holo_session (laser-off trials excluded), then holo.laser_off_as_blank(rim=3) as
  followers.run does, so laser-off trials from the interior of off blocks are extra blank trials
  (column laser_off_blank).
- Units and traces: followers.population (holo iscell ROIs + every stimulated cell); the row order is that
  of follower_units.csv (checked on save).
- Amplitude: followers.amplitude_matrix, mean dF/F 0.5..2 s minus mean -2..0 s after each train onset.
- Success: target_trial_responses.csv (session_overview_holography).
- target_pct: the fraction of the target's own null amplitudes below the trial's amplitude, with the null
  of target_responses: blank trials and trials whose target is >= 50 px from the cell, excluding the
  cell's own trials, trials starting <= 8 s after one of them, and the laser-off blanks (target_responses
  ran before they were added). success == (target_pct > ~0.95), up to the quantile interpolation.

Run from the repo root, one session at a time (reads the session's dF/F from the share):

    python -m musicboxes.holography.trial_amplitudes 001 holo-001 seq3-007

Outputs (output folder): trial_amplitudes.npz (A: (n_units, n_trials) float32, units, trial) and
trial_amplitudes_trials.csv (one row per column of A: trial, condition, source_roi, is_blank,
laser_off_blank, rep, onset_time, target_x_holo, target_y_holo, success, target_amp, target_pct).
"""

import argparse

import numpy as np
import pandas as pd

from ceph_paths import ceph_path
import musicboxes.holography.holo_io as hio
import musicboxes.holography.holo_functions as holo
import musicboxes.holography.followers as fol


def target_percentiles(session, units, A, null_dist_px=50, null_exclude_s=8):
    """(target_amp, target_pct) per trial column of A; NaN for blank trials and targets without a trace."""
    t = session['trials']
    amp, pct = np.full(len(t), np.nan), np.full(len(t), np.nan)
    unit_of_source = dict(zip(units.source_roi, units.index))
    lob = t.laser_off_blank.values.astype(bool) if 'laser_off_blank' in t else np.zeros(len(t), bool)
    tx, ty = t.target_x_holo.values, t.target_y_holo.values
    onset = t.onset_time.values
    for roi in t.source_roi[~t.is_blank].unique():
        i = unit_of_source.get(roi)
        if i is None:
            continue
        own = (t.source_roi == roi).values
        x, y = holo.cell_centroid(session, roi)
        with np.errstate(invalid='ignore'):
            far = np.hypot(tx - x, ty - y) >= null_dist_px
        dt = onset[:, None] - onset[own][None, :]
        after_own = ((dt > 0) & (dt <= null_exclude_s)).any(1)
        null = (t.is_blank.values | far) & ~own & ~after_own & ~lob
        a_null = A[i, null]
        a_null = a_null[np.isfinite(a_null)]
        a_own = A[i, own]
        amp[own] = a_own
        pct[own] = (a_null[None, :] < a_own[:, None]).mean(1)
    return amp, pct


def run(mouse, holo_tag, source_tag, project_root=hio.PROJECT_ROOT, holo_suffix='SR', laser_off_rim=3):
    session = holo.load_holo_session(mouse, holo_tag, source_tag, project_root, holo_suffix)
    if laser_off_rim is not None and not session['trials_all'].laser_on.all():
        session = holo.laser_off_as_blank(session, laser_off_rim)
    out = session['paths']['output']
    print('Population ...')
    units, traces = fol.population(session)
    ref = out / 'follower_units.csv'
    if ref.exists() and not np.array_equal(pd.read_csv(ref).unit.values.astype(str), units.unit.values.astype(str)):
        raise ValueError('population differs from follower_units.csv: rerun followers.py for this session first')
    t = session['trials']
    print(f'Amplitudes: {len(units)} units x {len(t)} trials ...')
    A = fol.amplitude_matrix(traces, t.onset_frame.values, session['fs'])
    amp, pct = target_percentiles(session, units, A)
    succ = fol.trial_success(session)
    tab = t[['trial', 'condition', 'source_roi', 'is_blank', 'rep', 'onset_time', 'target_x_holo', 'target_y_holo']].copy()
    tab['laser_off_blank'] = t.laser_off_blank.values if 'laser_off_blank' in t else False
    tab['success'] = t.trial.map(succ)
    tab['target_amp'], tab['target_pct'] = amp, pct
    np.savez_compressed(out / 'trial_amplitudes.npz', A=A.astype(np.float32), units=units.unit.values.astype(str),
                        trial=t.trial.values)
    tab.to_csv(out / 'trial_amplitudes_trials.csv', index=False)
    own = tab[~tab.is_blank & tab.success.notna()]
    agree = ((own.target_pct > 0.95) == own.success.astype(bool)).mean()
    print(f'target trials: {len(own)}; success agrees with target_pct > 0.95 in {100 * agree:.1f}% '
          f'(differences only from quantile interpolation)')
    failed = own[~own.success.astype(bool)]
    print('failed trials by target_pct: ' + ', '.join(f'< {q}: {int((failed.target_pct < q).sum())}'
                                                     for q in (0.25, 0.5, 0.75, 0.95)) + f' (of {len(failed)})')
    print(f'Saved trial_amplitudes.npz / trial_amplitudes_trials.csv to {out}')
    return A, units, tab


def _cli():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mouse')
    p.add_argument('holo_tag')
    p.add_argument('source_tag')
    p.add_argument('--project-root', default=str(hio.PROJECT_ROOT))
    p.add_argument('--holo-suffix', default='SR')
    a = p.parse_args()
    run(a.mouse, a.holo_tag, a.source_tag, ceph_path(a.project_root), a.holo_suffix)


if __name__ == '__main__':
    _cli()

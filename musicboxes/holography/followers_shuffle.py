"""Single-session follower figures without failed trials as the comparison: shuffle controls instead.

Add-on (Dec 2026) for holography_summary.ipynb. followers.py and gp_vs_untuned.py compare a target's
successful trials with its failed trials (fol_3 pooled test, fol_5 / fol_6 phase, gpu_2) and draw failed
trials next to successful ones (fol_1, fol_4). A failed trial, however, only missed the success cut-off
(target response above the 95th percentile of its null): many sit just below it, and the target may still
have fired and influenced the population, so failed trials are not a clean control (decided with the user;
see holo_collate.py). This module makes the replacement figures for one session; it reads the outputs of
followers.py (and trial_amplitudes.py) and leaves those modules and their figures untouched.

Analyses use musicboxes/holography/holo_collate.py restricted to this session (same functions as the
cross-session notebook holography_collated.ipynb, same cache in analysis/holography_collated/cache), so
single-session and pooled results are computed identically:
  fol_7_distance_shuffle      response by distance from the target on successful trials vs responder
                              positions shuffled (holo_collate.distance_profile)
  fol_8_phase_shuffle[_10bins] response by phase-bin difference and continuous phase difference vs phase
                              labels shuffled (holo_collate.phase_distance_profile), 6 and 10 bins
  fol_9_phase_matrix_shuffle  target phase bin x responder phase bin vs phase shuffle (holo_collate.phase_matrix)
  fol_10_*                    the same three on clearly failed trials only (target response below
                              clear_fail_pct of its own null; needs trial_amplitudes.py, which is run here
                              if its output is missing), plus where the failed trials fall
  fol_1_overview_successful   followers.plot_overview without the failed-trial lines
  fol_4_trial_correlation_successful  followers.plot_trial_correlation with successful and blank trials only
                              (blank = no stimulation, the clean control for shared trial-by-trial activity)
  gpu_2_followers_successful  GP-tuned vs untuned targets (gp_vs_untuned.follower_compare) on successful
                              trials only; only made when both classes have >= 5 targets
Tables (output folder): follower_shuffle_distance.csv, follower_shuffle_phase[_10bins].csv,
follower_shuffle_phase_matrix.csv (+ _diag), the same with _clear_failed, gpu_followers_successful.csv.

Run from the repo root (seconds once followers.py and trial_amplitudes.py have run):

    python -m musicboxes.holography.followers_shuffle 001 holo-001 seq3-007 [--measure z_se]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ceph_paths import ceph_path
import musicboxes.holography.holo_io as hio
import musicboxes.holography.holo_collate as col
import musicboxes.holography.followers as fol
import musicboxes.holography.gp_vs_untuned as gpu


def session_data(mouse, holo_tag, project_root=hio.PROJECT_ROOT):
    """Collate (or reuse the cache of) one session; returns (data dict as holo_collate.load_all, session record)."""
    mouse = str(mouse).removeprefix('sub-')
    sessions = col.discover_sessions(project_root)
    rec = sessions[sessions.session_id == f'{mouse}_{holo_tag}']
    if rec.empty:
        raise FileNotFoundError(f'sub-{mouse} {holo_tag} not found (needs roi_match_<source>.csv in its output folder)')
    cache = col.collated_dir(project_root) / 'cache'
    print('cache:', col.collate_session(rec.iloc[0].to_dict(), cache))
    return col.load_all(rec, cache), rec.iloc[0]


def plot_gpu_followers(per, obs, table, zc, save_path=None):
    """gp_vs_untuned.plot_followers with successful (and blank, for the correlation) trials only."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
    for ax, c, lab in ((axes[0], 'mean_z', 'mean effect on cells >= 25 px (Welch t)'),
                       (axes[1], 'mean_absz', 'mean |effect| on cells >= 25 px')):
        for k, x in (('T', 0), ('U', 1)):
            v = per[(per.trial_set == 'successful') & (per.cls == k)][c]
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(v)), v, s=12, color=gpu.CLS_COL[k])
            ax.plot([x - 0.15, x + 0.15], [v.median()] * 2, color='k', lw=2)
        pv = table[(table.analysis == f'per-target {c}') & (table.trial_set == 'successful')].p
        ax.set_xticks([0, 1], [gpu.CLS_LABEL['T'], gpu.CLS_LABEL['U']])
        ax.set_title(f'successful trials; Mann-Whitney p = {pv.iloc[0]:.2g}' if len(pv) else '', fontsize=9)
        ax.axhline(0 if c == 'mean_z' else 0.8, color='0.6', lw=0.8, ls='--')
        ax.set_ylabel(lab)
        col._despine(ax)
    ax = axes[2]
    lim = np.nanmax(np.abs(obs.values))
    im = ax.imshow(obs.values, cmap=gpu._div_cmap(), vmin=-lim, vmax=lim)
    pm = table[table.analysis.str.startswith('sender')].set_index('analysis').p
    for i, s in enumerate(obs.index):
        for j, r in enumerate(obs.columns):
            ax.text(j, i, f"{obs.loc[s, r]:.3f}\np={pm[f'sender {s} -> receiver {r} mean z']:.2g}", ha='center',
                    va='center', fontsize=8)
    ax.set_xticks(range(3), [gpu.CLS_LABEL[k] for k in obs.columns], fontsize=8)
    ax.set_yticks(range(2), [gpu.CLS_LABEL[k] for k in obs.index], fontsize=8)
    ax.set_xlabel('receiver')
    ax.set_ylabel('stimulated target (sender)')
    ax.set_title('mean effect (Welch t), successful trials\np: tuned labels permuted within trace source', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[3]
    if zc is not None:
        sets = [s for s in ('successful', 'blank') if s in set(zc.trial_set)]
        for i, ts in enumerate(sets):
            for k, dx in (('T', -0.17), ('U', 0.17)):
                v = zc[(zc.trial_set == ts) & (zc.cls == k)].z_corr
                ax.scatter(i + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=12, color=gpu.CLS_COL[k],
                           label=gpu.CLS_LABEL[k] if i == 0 else None)
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.median()] * 2, color='k', lw=2)
        tp = table[table.analysis.str.startswith('within-trial')].set_index('trial_set').p
        ax.set_xticks(range(len(sets)), [f'{s}\np={tp.get(s, np.nan):.2g}' for s in sets])
        ax.set_ylabel('within-trial correlation with other cells\n(median shift-corrected z per target)')
        ax.legend(frameon=False, fontsize=8)
        col._despine(ax)
    else:
        ax.set_axis_off()
    fig.suptitle('Followers of GP-tuned vs untuned targets, successful trials (blank: no stimulation)')
    fig.tight_layout()
    return col._save(fig, save_path)


def run(mouse, holo_tag, source_tag, project_root=hio.PROJECT_ROOT, holo_suffix='SR', measure='delta', n_perm=1000,
        phase_null='cells', clear_fail_pct=0.5, make_trial_amplitudes=True, show=False):
    mouse = str(mouse).removeprefix('sub-')
    root = Path(ceph_path(project_root))
    out = None
    data, rec = session_data(mouse, holo_tag, root)
    out = Path(rec.out_dir)
    if make_trial_amplitudes and not (out / 'trial_amplitudes.npz').exists():
        import musicboxes.holography.trial_amplitudes as tamp
        print('trial_amplitudes.npz missing: computing it (reads the dF/F from the share) ...')
        tamp.run(mouse, holo_tag, source_tag, root, holo_suffix)
        data, rec = session_data(mouse, holo_tag, root)
    fig_dir = root / 'analysis' / f'sub-{mouse}' / holo_tag
    fig_dir.mkdir(parents=True, exist_ok=True)
    pairs = data['pairs']
    figs = []

    def analyses(p, trial_set, sfx, tab_sfx):
        d = col.distance_profile(p, measure, trial_set=trial_set, n_perm=n_perm)
        figs.append(col.plot_distance_profile(d, fig_dir / f'fol_{sfx[0]}_distance_{sfx[1]}.png'))
        d['summ'].to_csv(out / f'follower_shuffle_distance{tab_sfx}.csv', index=False)
        res = {'distance': d}
        for nb in ((6, 10) if trial_set == 'successful' else (6,)):
            r = col.phase_distance_profile(p, nb, measure, trial_set=trial_set, n_perm=n_perm, null=phase_null)
            b = '' if nb == 6 else '_10bins'
            name = f'fol_{sfx[2]}_phase_{sfx[1]}{b}'
            figs.append(col.plot_phase_distance(r, fig_dir / f'{name}.png'))
            r['summ'].assign(p_omnibus=r['p_omnibus']).to_csv(out / f'follower_shuffle_phase{b}{tab_sfx}.csv', index=False)
            res[f'phase{b}'] = r
        m = col.phase_matrix(p, 6, measure, trial_set=trial_set, n_perm=n_perm, null=phase_null)
        figs.append(col.plot_phase_matrix(m, fig_dir / f'fol_{sfx[3]}_phase_matrix_{sfx[1]}.png'))
        m['diag'].to_csv(out / f'follower_shuffle_phase_matrix_diag{tab_sfx}.csv', index=False)
        lab = [f'{i / 6:.2f}-{(i + 1) / 6:.2f}' for i in range(6)]
        pd.concat({k: pd.DataFrame(m[k], index=pd.Index(lab, name='target_bin'), columns=lab) for k in ('mean', 'z', 'q')},
                  names=['stat']).to_csv(out / f'follower_shuffle_phase_matrix{tab_sfx}.csv')
        res['matrix'] = m
        return res

    print(f'Successful trials vs shuffles ({measure}, {n_perm} shuffles) ...')
    results = {'successful': analyses(pairs, 'successful', ('7', 'shuffle', '8', '9'), '')}
    if data['trialamp']:
        print(f'Clearly failed trials (target below {clear_fail_pct} of its null) ...')
        f, tab = col.failed_trial_distribution(data['trialamp'], clear_fail_pct,
                                               save_path=fig_dir / 'fol_10_failed_trials.png')
        figs.append(f)
        clear = col.pairs_from_trials(data['trialamp'], lambda t: t.success.eq(False) & (t.target_pct < clear_fail_pct),
                                      name='clear_failed')
        results['clear_failed_trials'] = tab
        if len(clear):
            results['clear_failed'] = analyses(clear, 'clear_failed', ('10', 'clear_failed', '10', '10'), '_clear_failed')

    print('Successful-only versions of fol_1 and fol_4 ...')
    fp = pd.read_csv(out / 'follower_pairs.csv')
    resp = pd.read_csv(out / 'target_responses.csv')
    fs = fp[fp.trial_set != 'failed'].copy()
    hit = (fs.trial_set == 'successful') & ~fs['self'] & fs.sig_at_main_cutoff.astype(bool) & (fs.q < 0.05)
    fs.attrs['p_cut'] = fs.p[hit].max() if hit.any() else 0.0      # attrs are not kept in the csv
    figs.append(fol.plot_overview(fs, resp, fig_dir / 'fol_1_overview_successful.png'))
    tc_path = out / 'follower_trial_corr.csv'
    tc = pd.read_csv(tc_path) if tc_path.exists() else None
    if tc is not None:
        tcs = tc[tc.trial_set != 'failed']
        f = fol.plot_trial_correlation(tcs, fp)
        f.suptitle('Within-trial lagged correlation of target and unit (0..4 s after onset), corrected by the trial-shuffled '
                   'shift predictor; blank trials (no stimulation) as the control for shared trial-by-trial activity')
        figs.append(col._save(f, fig_dir / 'fol_4_trial_correlation_successful.png'))

    targets = gpu.targets_table(out)
    if min(int(targets.tuned.sum()), int((~targets.tuned).sum())) >= 5:
        print('GP-tuned vs untuned targets, successful trials ...')
        units = pd.read_csv(out / 'follower_units.csv')
        table, per, obs, zc = gpu.follower_compare(fp[fp.trial_set == 'successful'],
                                                   tcs if tc is not None else None, units, targets)
        table = table[table.trial_set != 'failed']
        table.to_csv(out / 'gpu_followers_successful.csv', index=False)
        figs.append(plot_gpu_followers(per, obs, table, zc, fig_dir / 'gpu_2_followers_successful.png'))
        results['gpu'] = table
    print(f'Saved fol_1/4/7/8/9/10 figures to {fig_dir} and follower_shuffle_*.csv to {out}')
    if show:
        plt.show()
    else:
        for f in figs:
            plt.close(f)
    return results


def _cli():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mouse')
    p.add_argument('holo_tag')
    p.add_argument('source_tag')
    p.add_argument('--project-root', default=str(hio.PROJECT_ROOT))
    p.add_argument('--holo-suffix', default='SR')
    p.add_argument('--measure', default='delta', choices=['delta', 'z_se'])
    p.add_argument('--n-perm', type=int, default=1000)
    p.add_argument('--phase-null', default='cells', choices=['cells', 'responders', 'targets'])
    p.add_argument('--clear-fail-pct', type=float, default=0.5)
    a = p.parse_args()
    run(a.mouse, a.holo_tag, a.source_tag, ceph_path(a.project_root), a.holo_suffix, a.measure, a.n_perm,
        a.phase_null, a.clear_fail_pct)


if __name__ == '__main__':
    _cli()

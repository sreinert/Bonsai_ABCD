"""Goal-progress (GP) tuned vs untuned targets: do they differ in stimulation success, followers and coupling?

Why this module exists
----------------------
sub-003 had too few GP-tuned cells in its source session (seq3-009: 33 of 80 tracked cells), so every
tracked cell was stimulated regardless of tuning (33 tuned + 47 untuned targets), which gives a
within-session comparison the earlier sessions (all targets tuned) cannot. It is an add-on that only
reads the outputs of the standard steps, so they stay unchanged:
    target_responses / response_factors_cells.csv (session_overview_holography, response_factors),
    follower_pairs.csv / follower_trial_corr.csv (followers), glm_coupling[_<cond>].npz +
    glm_units[_<cond>].csv (glm_coupling); tuning = stim_trials gp_tuned (from the source session's
    gp_cell_table; identical to the GLM units' phase being defined).
Laser-off trials are already excluded upstream (laser_check). Run from the repo root after those steps:

    python -m musicboxes.holography.gp_vs_untuned 003 holo-002 seq3-009

1. Stimulation success (gpu_1_success). Per target: fraction of successful trials, mean response,
   responsive (FDR), tuned vs untuned (Mann-Whitney / Fisher). Because success depends strongly on
   where the target is (distance from the FOV centre, eye flash = light delivered to the spot) and on
   whether its trace is a suite2p ROI or a projected mask, these are compared between the classes too,
   and a per-cell regression (fraction successful ~ tuned + distance + eye flash + matched) gives the
   tuning effect adjusted for them.
2. Followers (gpu_2_followers). There are no significant single followers in sub-003, so per target the
   pooled effect on all other cells >= 25 px away: mean Welch t (z_se) and mean |z_se| on successful
   and failed trials; and a sender x receiver table (tuned target -> tuned target / untuned target /
   non-target cell) of the mean z_se on successful trials. Within-trial correlation (follower_trial_corr,
   shift-predictor corrected z) per target, successful vs blank trials.
3. Coupling GLM (gpu_3_glm). From the instant and directed weight matrices (receiver x sender, diagonal
   = own past, excluded): mean beta for each sender class x receiver class (T = tuned target, U =
   untuned target, O = other cell), for the full session and, when present, peri_stim and post_stim;
   and per unit the coupling gain (cv R^2 - cv R^2 without the other cells). Contrasts: TT - UU (are
   tuned cells more coupled among themselves than untuned ones?), T-sender - U-sender (do tuned cells
   drive the population more?), T-receiver - U-receiver, gain T - U.

Tests across classes permute the tuned / untuned labels among the targets, within trace source
(matched / projected; n_perm, positions and all weights fixed), so they test the label, not the cells'
layout or trace source; the median pair distance per class pair is reported as a check, since tuned
cells could be spatially clustered and coupling falls with distance.

Outputs: gpu_*.png in the analysis folder; gpu_success.csv, gpu_success_glm.csv, gpu_followers.csv,
gpu_glm.csv in the output folder.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import era_brewer
from ceph_paths import ceph_path
import musicboxes.holography.holo_io as hio

CLS = ('T', 'U', 'O')
CLS_LABEL = {'T': 'GP-tuned target', 'U': 'untuned target', 'O': 'other cell'}
_c = era_brewer.era_brew('Lover1', n=4, brew_type='discrete')
CLS_COL = {'T': _c[0], 'U': _c[2], 'O': _c[3]}
DIRECT_PX = 25


def _despine(ax):
    ax.spines[['top', 'right']].set_visible(False)


def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


# ---------------------------------------------------------------- inputs

def targets_table(out):
    """One row per stimulated cell: response metrics, position / flash factors, tuned (bool), phase."""
    st = pd.read_csv(out / 'stim_trials.csv')
    tg = st[~st.is_blank].drop_duplicates('condition').set_index('source_roi')
    path = out / 'response_factors_cells.csv'
    c = pd.read_csv(path if path.exists() else out / 'target_responses.csv')
    c['tuned'] = c.source_roi.map(tg.gp_tuned).astype(bool)
    c['phase'] = c.source_roi.map(tg.preferred_phase)
    c['cls'] = np.where(c.tuned, 'T', 'U')
    return c[c.n_trials > 0].reset_index(drop=True)


def unit_classes(units, targets):
    """T / U / O per GLM or follower unit (by its stimulated source_roi)."""
    tuned = dict(zip(targets.source_roi, targets.tuned))
    return np.array([('T' if tuned[s] else 'U') if s in tuned else 'O' for s in units.source_roi])


def _perm_labels(targets, n_perm, rng):
    """n_perm shuffles of the tuned labels across targets, as {source_roi: tuned} dicts. Shuffled within
    trace source (matched suite2p ROI / projected mask): in sub-003 tuned targets are matched twice as
    often (42% vs 21%), and projected-mask traces could couple differently, so the null keeps each
    class's mix of trace sources."""
    src, lab = targets.source_roi.values, targets.tuned.values
    strata = [np.flatnonzero(targets.status.values == s) for s in np.unique(targets.status.values)]
    out = []
    for _ in range(n_perm):
        p = lab.copy()
        for idx in strata:
            p[idx] = rng.permutation(lab[idx])
        out.append(dict(zip(src, p)))
    return out


# ---------------------------------------------------------------- 1. success

def success_compare(c):
    rows = []
    for col, kind in (('frac_success', 'mw'), ('n_success', 'mw'), ('amp_mean', 'mw'), ('z_vs_other', 'mw'),
                      ('responsive', 'fisher'), ('target_dist_centre_px', 'mw'), ('eye_flash', 'mw'),
                      ('green_contrast', 'mw'), ('null_thr', 'mw'), ('matched', 'fisher')):
        if col == 'matched':
            c = c.assign(matched=c.status == 'matched')
        if col not in c:
            continue
        t, u = c[c.tuned][col].dropna(), c[~c.tuned][col].dropna()
        if kind == 'fisher':
            tab = [[int(t.sum()), int(len(t) - t.sum())], [int(u.sum()), int(len(u) - u.sum())]]
            p = stats.fisher_exact(tab).pvalue
            rows.append({'measure': col, 'tuned': t.mean(), 'untuned': u.mean(), 'stat': 'fraction', 'p': p,
                         'n_tuned': len(t), 'n_untuned': len(u)})
        else:
            p = stats.mannwhitneyu(t, u).pvalue if len(t) and len(u) else np.nan
            rows.append({'measure': col, 'tuned': t.median(), 'untuned': u.median(), 'stat': 'median', 'p': p,
                         'n_tuned': len(t), 'n_untuned': len(u)})
    return pd.DataFrame(rows)


def success_glm(c):
    """Per-cell linear regression of the fraction of successful trials on tuning, adjusted for position
    (distance from the FOV centre, z-scored), light delivered (eye flash, z-scored) and trace source
    (matched suite2p ROI vs projected mask); HC3 robust SEs. One observation per cell: a binomial GLM
    over trials treats a cell's ~10 trials as independent (sub-003: p = 0.0002 for tuning alone, vs
    Mann-Whitney on the per-cell fractions p = 0.13), and its estimated dispersion (0.48) would shrink
    the SEs further instead of correcting that."""
    import statsmodels.api as sm
    d = c.assign(matched=(c.status == 'matched').astype(float), tuned=c.tuned.astype(float)).dropna(
        subset=['target_dist_centre_px', 'eye_flash'])
    X = d[['tuned', 'target_dist_centre_px', 'eye_flash', 'matched']].copy()
    for k in ('target_dist_centre_px', 'eye_flash'):
        X[k] = (X[k] - X[k].mean()) / X[k].std()
    rows = []
    for name, cols in (('tuned only', ['tuned']), ('adjusted', list(X.columns))):
        fit = sm.OLS(d.frac_success.values, sm.add_constant(X[cols])).fit(cov_type='HC3')
        for k in cols:
            rows.append({'model': name, 'term': k, 'coef': fit.params[k], 'se': fit.bse[k], 'p': fit.pvalues[k],
                         'r2': fit.rsquared, 'n_cells': len(d)})
    return pd.DataFrame(rows)


def plot_success(c, table, glm, save_path=None):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.4))
    rng = np.random.default_rng(0)
    for ax, col, lab in ((axes[0], 'frac_success', 'fraction successful trials'),
                         (axes[1], 'amp_mean', 'mean own response (dF/F)'),
                         (axes[2], 'target_dist_centre_px', 'target distance from FOV centre (px)'),
                         (axes[3], 'eye_flash', 'eye flash (light at the target spot)')):
        if col not in c:
            ax.set_axis_off()
            continue
        for i, k in enumerate('TU'):
            v = c[c.cls == k][col].dropna()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=CLS_COL[k], alpha=0.8)
            ax.plot([i - 0.25, i + 0.25], [v.median()] * 2, color='k', lw=2)
        p = table.set_index('measure').p.get(col, np.nan)
        ax.set_xticks([0, 1], [f"tuned (n={int((c.cls == 'T').sum())})", f"untuned (n={int((c.cls == 'U').sum())})"])
        ax.set_ylabel(lab)
        ax.set_title(f'Mann-Whitney p={p:.2g}', fontsize=9)
        _despine(ax)
    ax = axes[4]
    for k in 'TU':
        d = c[c.cls == k]
        ax.scatter(d.target_dist_centre_px, d.frac_success, s=14, color=CLS_COL[k], label=CLS_LABEL[k])
    g = glm[(glm.model == 'adjusted') & (glm.term == 'tuned')].iloc[0]
    g0 = glm[(glm.model == 'tuned only') & (glm.term == 'tuned')].iloc[0]
    ax.set_title(f"tuned - untuned success fraction (per-cell regression):\n{g0.coef:+.2f} (p={g0.p:.2g}) raw; "
                 f"{g.coef:+.2f} (p={g.p:.2g}) adjusted\n(distance, eye flash, matched)", fontsize=9)
    ax.set_xlabel('target distance from FOV centre (px)')
    ax.set_ylabel('fraction successful trials')
    ax.legend(frameon=False, fontsize=8)
    _despine(ax)
    t = table.set_index('measure')
    fig.suptitle(f"Stimulation success, GP-tuned vs untuned targets; responsive {t.loc['responsive', 'tuned']:.0%} vs "
                 f"{t.loc['responsive', 'untuned']:.0%} (Fisher p={t.loc['responsive', 'p']:.2g})")
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------- 2. followers

def follower_per_target(pairs, targets):
    p = pairs[~pairs.self & ~(pairs.dist_px < DIRECT_PX)]
    g = p.groupby(['trial_set', 'target_source_roi'])
    per = pd.DataFrame({'mean_z': g.z_se.mean(), 'mean_absz': g.z_se.apply(lambda z: z.abs().mean()),
                        'frac_p01': g.p.apply(lambda x: (x < 0.01).mean()), 'n_pairs': g.size()}).reset_index()
    per['cls'] = per.target_source_roi.map(dict(zip(targets.source_roi, targets.cls)))
    return per.dropna(subset=['cls'])


def follower_matrix(pairs, units, targets, labels=None):
    """Mean over targets of the mean z_se (successful trials, >= 25 px) per sender x receiver class."""
    tuned = labels if labels is not None else dict(zip(targets.source_roi, targets.tuned))
    p = pairs[(pairs.trial_set == 'successful') & ~pairs.self & ~(pairs.dist_px < DIRECT_PX)]
    usrc = dict(zip(units.unit, units.source_roi))
    cls_of = lambda s: ('T' if tuned[s] else 'U') if s in tuned else 'O'
    s_cls = p.target_source_roi.map(cls_of).values
    r_cls = p.unit.map(usrc).map(cls_of).values
    df = pd.DataFrame({'t': p.target_source_roi.values, 's': s_cls, 'r': r_cls, 'z': p.z_se.values})
    m = df.groupby(['s', 'r', 't']).z.mean().groupby(['s', 'r']).mean()
    return m.unstack().reindex(index=['T', 'U'], columns=list(CLS))


def follower_compare(pairs, tc, units, targets, n_perm=2000, seed=0):
    per = follower_per_target(pairs, targets)
    rows = []
    for ts in ('successful', 'failed'):
        d = per[per.trial_set == ts]
        for col in ('mean_z', 'mean_absz', 'frac_p01'):
            t, u = d[d.cls == 'T'][col], d[d.cls == 'U'][col]
            rows.append({'analysis': f'per-target {col}', 'trial_set': ts, 'tuned': t.median(), 'untuned': u.median(),
                         'n_tuned': len(t), 'n_untuned': len(u),
                         'p': stats.mannwhitneyu(t, u).pvalue if len(t) and len(u) else np.nan})
    obs = follower_matrix(pairs, units, targets)
    rng = np.random.default_rng(seed)
    null = np.stack([follower_matrix(pairs, units, targets, lab).values for lab in _perm_labels(targets, n_perm, rng)])
    for i, s in enumerate(obs.index):
        for j, r in enumerate(obs.columns):
            v = obs.loc[s, r]
            nz = null[:, i, j]
            rows.append({'analysis': f'sender {s} -> receiver {r} mean z', 'trial_set': 'successful', 'tuned': v,
                         'untuned': np.nan, 'n_tuned': np.nan, 'n_untuned': np.nan,
                         'p': (np.abs(nz - np.nanmean(nz)) >= abs(v - np.nanmean(nz))).mean()})
    if tc is not None:
        tc = tc.assign(cls=tc.target_source_roi.map(dict(zip(targets.source_roi, targets.cls))))
        z = tc.groupby(['trial_set', 'target_source_roi', 'cls']).z_corr.median().reset_index()
        for ts in z.trial_set.unique():
            d = z[z.trial_set == ts]
            t, u = d[d.cls == 'T'].z_corr, d[d.cls == 'U'].z_corr
            rows.append({'analysis': 'within-trial correlation, median z per target', 'trial_set': ts,
                         'tuned': t.median(), 'untuned': u.median(), 'n_tuned': len(t), 'n_untuned': len(u),
                         'p': stats.mannwhitneyu(t, u).pvalue if len(t) and len(u) else np.nan})
    return pd.DataFrame(rows), per, obs, z if tc is not None else None


def plot_followers(per, obs, table, zc, save_path=None):
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.4))
    rng = np.random.default_rng(0)
    for ax, col, lab in ((axes[0], 'mean_z', 'mean effect on cells >= 25 px (Welch t)'),
                         (axes[1], 'mean_absz', 'mean |effect| on cells >= 25 px')):
        for i, ts in enumerate(('successful', 'failed')):
            for k, dx in (('T', -0.17), ('U', 0.17)):
                v = per[(per.trial_set == ts) & (per.cls == k)][col]
                ax.scatter(i + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=12, color=CLS_COL[k],
                           label=CLS_LABEL[k] if i == 0 else None)
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.median()] * 2, color='k', lw=2)
        tt = table[table.analysis == f'per-target {col}'].set_index('trial_set').p
        ax.set_xticks([0, 1], [f"successful (p={tt.get('successful', np.nan):.2g})", f"failed (p={tt.get('failed', np.nan):.2g})"])
        ax.axhline(0 if col == 'mean_z' else 0.8, color='0.6', lw=0.8, ls='--')
        ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=8)
        _despine(ax)
    ax = axes[2]
    lim = np.nanmax(np.abs(obs.values))
    im = ax.imshow(obs.values, cmap=_div_cmap(), vmin=-lim, vmax=lim)
    pm = table[table.analysis.str.startswith('sender')].set_index('analysis').p
    for i, s in enumerate(obs.index):
        for j, r in enumerate(obs.columns):
            ax.text(j, i, f"{obs.loc[s, r]:.3f}\np={pm[f'sender {s} -> receiver {r} mean z']:.2g}", ha='center',
                    va='center', fontsize=8)
    ax.set_xticks(range(3), [CLS_LABEL[k] for k in obs.columns], fontsize=8)
    ax.set_yticks(range(2), [CLS_LABEL[k] for k in obs.index], fontsize=8)
    ax.set_xlabel('receiver')
    ax.set_ylabel('stimulated target (sender)')
    ax.set_title('mean effect (Welch t), successful trials\np: tuned labels permuted within trace source', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[3]
    if zc is not None:
        sets = [s for s in ('successful', 'failed', 'blank') if s in set(zc.trial_set)]
        for i, ts in enumerate(sets):
            for k, dx in (('T', -0.17), ('U', 0.17)):
                v = zc[(zc.trial_set == ts) & (zc.cls == k)].z_corr
                ax.scatter(i + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=12, color=CLS_COL[k])
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.median()] * 2, color='k', lw=2)
        tp = table[table.analysis.str.startswith('within-trial')].set_index('trial_set').p
        ax.set_xticks(range(len(sets)), [f'{s}\np={tp.get(s, np.nan):.2g}' for s in sets])
        ax.set_ylabel('within-trial correlation with other cells\n(median shift-corrected z per target)')
        _despine(ax)
    else:
        ax.set_axis_off()
    fig.suptitle('Followers: effect of stimulating GP-tuned vs untuned targets on the other cells')
    fig.tight_layout()
    return _save(fig, save_path)


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('div', era_brewer.era_brew('Lover1', n=256, brew_type='continuous'))


# ---------------------------------------------------------------- 3. GLM

def _class_means(beta, cls):
    """Mean beta for every sender class x receiver class (receiver x sender matrix, diagonal excluded)."""
    b = beta.copy()
    np.fill_diagonal(b, np.nan)
    out = np.full((3, 3), np.nan)                               # [sender, receiver]
    for i, s in enumerate(CLS):
        for j, r in enumerate(CLS):
            out[i, j] = np.nanmean(b[np.ix_(cls == r, cls == s)])
    return out


def _contrasts(m, gain, cls):
    T, U = 0, 1
    return {'TT - UU': m[T, T] - m[U, U],
            'T sender - U sender (to all)': np.nanmean(m[T]) - np.nanmean(m[U]),
            'T receiver - U receiver (from all)': np.nanmean(m[:, T]) - np.nanmean(m[:, U]),
            'coupling gain T - U': np.nanmean(gain[cls == 'T']) - np.nanmean(gain[cls == 'U'])}


def glm_compare(out, targets, conditions=('full', 'peri_stim', 'post_stim'), n_perm=2000, seed=0):
    rows, mats = [], {}
    rng = np.random.default_rng(seed)
    for cond in conditions:
        sfx = '' if cond == 'full' else f'_{cond}'
        if not (out / f'glm_coupling{sfx}.npz').exists():
            continue
        z = np.load(out / f'glm_coupling{sfx}.npz', allow_pickle=True)
        units = pd.read_csv(out / f'glm_units{sfx}.csv')
        cls = unit_classes(units, targets)
        xy = units[['x', 'y']].values
        dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        perms = [unit_classes(units, targets.assign(tuned=targets.source_roi.map(lab)))
                 for lab in _perm_labels(targets, n_perm, rng)]
        for model in ('instant', 'directed'):
            beta = z[f'{model}_beta']
            gain = units[f'cv_r2_{model}'].values - units[f'cv_r2_reduced_{model}'].values
            m = _class_means(beta, cls)
            mats[(cond, model)] = m
            obs = _contrasts(m, gain, cls)
            null = [_contrasts(_class_means(beta, pc), gain, pc) for pc in perms]
            for k, v in obs.items():
                nv = np.array([n[k] for n in null])
                rows.append({'condition': cond, 'model': model, 'contrast': k, 'observed': v,
                             'null_lo': np.nanpercentile(nv, 2.5), 'null_hi': np.nanpercentile(nv, 97.5),
                             'p_perm': (np.abs(nv - np.nanmean(nv)) >= abs(v - np.nanmean(nv))).mean()})
        tt = dist[np.ix_(cls == 'T', cls == 'T')][~np.eye((cls == 'T').sum(), dtype=bool)]
        uu = dist[np.ix_(cls == 'U', cls == 'U')][~np.eye((cls == 'U').sum(), dtype=bool)]
        rows.append({'condition': cond, 'model': 'distance check', 'contrast': 'median pair distance TT - UU (px)',
                     'observed': np.median(tt) - np.median(uu), 'null_lo': np.median(tt), 'null_hi': np.median(uu),
                     'p_perm': stats.mannwhitneyu(tt, uu).pvalue})
    return pd.DataFrame(rows), mats


def plot_glm(table, mats, save_path=None):
    conds = list(dict.fromkeys(c for c, _ in mats))
    fig, axes = plt.subplots(2, len(conds) + 1, figsize=(5 * len(conds) + 8, 8.5), squeeze=False,
                             gridspec_kw={'width_ratios': [1] * len(conds) + [1.6]})
    for row, model in enumerate(('instant', 'directed')):
        lim = np.nanmax([np.nanmax(np.abs(mats[(c, model)])) for c in conds])
        for j, cond in enumerate(conds):
            ax = axes[row, j]
            m = mats[(cond, model)]
            im = ax.imshow(m, cmap=_div_cmap(), vmin=-lim, vmax=lim)
            for i in range(3):
                for k in range(3):
                    ax.text(k, i, f'{m[i, k]:.4f}', ha='center', va='center', fontsize=8)
            ax.set_xticks(range(3), ['tuned', 'untuned', 'other'])
            ax.set_yticks(range(3), ['tuned', 'untuned', 'other'])
            ax.set_xlabel('receiver')
            ax.set_ylabel('sender')
            ax.set_title(f'{model}, {cond}: mean beta', fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.04)
        ax = axes[row, -1]
        d = table[(table.model == model)]
        labels, y = [], 0
        for cond in conds:
            for r in d[d.condition == cond].itertuples():
                ax.plot([r.null_lo, r.null_hi], [y, y], color='0.75', lw=6, solid_capstyle='butt')
                ax.plot(r.observed, y, 'o', color=CLS_COL['T'] if r.p_perm < 0.05 else '0.3')
                labels.append(f'{cond}: {r.contrast} (p={r.p_perm:.2g})')
                y += 1
            y += 0.5
        ax.set_yticks(_label_pos(d, conds), labels, fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color='k', lw=0.8)
        ax.set_xlabel(f'{model}: difference\n(grey: 95% of label permutations)')
        _despine(ax)
    fig.suptitle('Coupling GLM: weights by sender / receiver class (GP-tuned target, untuned target, other cell)')
    fig.tight_layout()
    return _save(fig, save_path)


def _label_pos(d, conds):
    pos, y = [], 0
    for cond in conds:
        n = (d.condition == cond).sum()
        pos += list(np.arange(y, y + n))
        y += n + 0.5
    return pos


# ---------------------------------------------------------------- run

def run(mouse, holo_tag, source_tag, project_root=hio.PROJECT_ROOT, holo_suffix='SR', n_perm=2000, show=False):
    paths = hio.session_paths(mouse, holo_tag, project_root, holo_suffix)
    out, fig_dir = paths['output'], paths['analysis']
    targets = targets_table(out)
    n_t, n_u = int(targets.tuned.sum()), int((~targets.tuned).sum())
    print(f'{len(targets)} targets with a trace: {n_t} GP-tuned, {n_u} untuned (source {source_tag})')
    if min(n_t, n_u) < 5:
        print('Too few targets in one class for a comparison; nothing to do.')
        return None
    figs = {}
    print('1. Stimulation success ...')
    succ = success_compare(targets)
    glm_s = success_glm(targets)
    succ.to_csv(out / 'gpu_success.csv', index=False)
    glm_s.to_csv(out / 'gpu_success_glm.csv', index=False)
    figs['success'] = plot_success(targets, succ, glm_s, fig_dir / 'gpu_1_success.png')
    print(succ.round(4).to_string(index=False))
    print(glm_s.round(4).to_string(index=False))

    print('2. Followers ...')
    pairs = pd.read_csv(out / 'follower_pairs.csv')
    units = pd.read_csv(out / 'follower_units.csv')
    tc = pd.read_csv(out / 'follower_trial_corr.csv') if (out / 'follower_trial_corr.csv').exists() else None
    fol, per, obs, zc = follower_compare(pairs, tc, units, targets, n_perm)
    fol.to_csv(out / 'gpu_followers.csv', index=False)
    figs['followers'] = plot_followers(per, obs, fol, zc, fig_dir / 'gpu_2_followers.png')
    print(fol.round(4).to_string(index=False))

    print('3. Coupling GLM ...')
    glm_t, mats = glm_compare(out, targets, n_perm=n_perm)
    glm_t.to_csv(out / 'gpu_glm.csv', index=False)
    figs['glm'] = plot_glm(glm_t, mats, fig_dir / 'gpu_3_glm.png')
    print(glm_t.round(4).to_string(index=False))
    print(f'Saved gpu_*.png to {fig_dir} and gpu_*.csv to {out}')
    if show:
        plt.show()
    else:
        for f in figs.values():
            plt.close(f)
    return succ, glm_s, fol, glm_t


def _cli():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mouse')
    p.add_argument('holo_tag')
    p.add_argument('source_tag')
    p.add_argument('--project-root', default=str(hio.PROJECT_ROOT))
    p.add_argument('--holo-suffix', default='SR')
    p.add_argument('--n-perm', type=int, default=2000)
    a = p.parse_args()
    run(a.mouse, a.holo_tag, a.source_tag, ceph_path(a.project_root), a.holo_suffix, a.n_perm)


if __name__ == '__main__':
    _cli()

"""Collate holographic photostimulation sessions: pool the single-session outputs across sessions and mice.

Used by holography_collated.ipynb (this folder):

    sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..', '..')))
    import musicboxes.holography.holo_collate as col

Workflow
--------
Every holo session is first processed on its own with holography_summary.ipynb (or the scripts it
lists: match_rois, stim_table, pupil/laser check, session_overview_holography, response_factors,
followers, glm_coupling). Those write per-session tables into
BehaviourAligned_robust/sub-XXX/ses-holo-NNN_date-.../ (the session's output folder). This module never
runs a single-session analysis. It only reads those tables, so the collation stays fast and cannot
change a session's results.

1. discover_sessions: every folder BehaviourAligned_robust/sub-*/ses-holo-* is a session. Its source
   session (whose cells were targeted, and whose gp_cell_table.csv gives their goal-progress phase) is
   read from the name of its roi_match_<source_tag>.csv, so new sessions and new mice need no registry.
2. status_table: which single-session step exists for each session, the command for each missing one,
   and which collation sections the session can enter. A partly processed session still enters the
   sections whose inputs it has.
3. collate_all / collate_session: per session, slim tables are extracted into a cache
   (analysis/holography_collated/cache/<session_id>/). Each group of tables ('targets', 'pairs', 'glm')
   stores a fingerprint (mtime and size of every input file). On a rerun a group is re-extracted only
   when it is new or an input changed (e.g. the session was reprocessed), or when forced; everything
   else is read from the cache. This keeps reads from the share (which drops connections) small. The
   pixel size (from a raw tif header) is cached too.
4. load_all: concatenation of all cached tables, with session_id / mouse / holo_tag / source_tag
   columns. All pooled analyses run on this, so a newly processed session enters every figure on the
   next run.

Cached tables (one per session, all with session columns)
---------------------------------------------------------
targets.csv     response_factors_cells.csv (target_responses + position, eye flash, brightness, mean
                motion over the cell's own trials) + preferred_phase / gp_tuned from the source session's
                gp_cell_table.csv (current version, falls back to stim_cells.csv) + um_per_px.
                tkey = '<session_id>:<source_roi>' (one stimulation experiment); nkey =
                '<mouse>|<source_tag>|<source_roi>' (one neuron, the same in every holo session that
                targeted it).
trials.csv      response_factors_trials.csv: one row per own trial (amp, success, rep, motion metrics).
pairs.csv.gz    follower_pairs.csv, successful and failed trial sets, self pairs dropped: response of
                every unit to every target (delta dF/F and z_se vs the unit's blank null; see followers.py),
                distance in px and um, the target's and the unit's preferred phase (unit phase via
                follower_units.src -> gp table; NaN for cells not tracked to the source session or not
                GP-tuned).
                Also unit_x/unit_y, target_x/target_y (holo px) and um_per_px for the position shuffle.
trialamp.npz,   trial_amplitudes.py outputs (optional step): A = (units x trials) response amplitudes,
trialamp_*.csv  the trial table (success, target_pct = percentile of the target's response within its own
                null) and the units with position and phase; pairs_from_trials() rebuilds the pair table
                for any trial subset with the definitions of followers.follower_stats (checked: it
                reproduces follower_pairs.csv for the successful trials).
glm_rsa.csv,    glm_rsa_conditions.csv and glm_rsa_condition_diffs.csv as written by glm_coupling.py.
glm_diffs.csv
glm_pairs.csv.gz  per condition x coupling model, every off-diagonal pair of GP-tuned units:
                beta (receiver <- sender, glm_coupling_<cond>.npz), zbeta (beta z-scored over the tuned
                pairs of that condition and model, as glm_coupling.zcurve does), phase_r, phase_s,
                dist_um. Phases from glm_units_<cond>.csv, i.e. those the GLM RSA used.

Pooling rules (all sections)
----------------------------
- Unit of analysis: the target = one stimulation experiment (session x source ROI), decided with the
  user (Dec 2026). A neuron targeted in two holo sessions (sub-001 holo-001 and holo-002 share source
  session seq3-007) counts twice; repeated_targets() reports how consistent such neurons were.
- Pair-level values (target x responder) are averaged per target first; statistics run over targets.
  Plots show the pooled mean +- sem over targets (bold) and every session separately (thin, session
  colours), so one large session cannot hide disagreement between sessions.
- Permutation tests shuffle labels within session only, so differences between sessions (noise level,
  number of blanks, laser power) cannot create an effect. Correlations across sessions use within-session
  ranks; the success regression has a session term.
- Mouse is carried in every table; with few mice the notebook reports n mice and n sessions and makes
  no claim at the mouse level.
- Phase bins: floor(phase * n_bins) and circular bin difference ((unit - target + n//2) % n - n//2), as in
  followers.phase_table / phase_delta, so the pooled plots read like fol_5_phase. Continuous phase
  differences are wrapped to [-0.5, 0.5).
- Response measure: 'delta' (mean dF/F on the target's trials minus the unit's blank-null mean) by
  default, or 'z_se' (Welch t; normalised per pair, so robust to sessions whose blank null is larger,
  e.g. sub-001 holo-002 with its 223 laser-off trials used as blanks).
- Population responses: only targets with >= 3 successful trials enter, because that is where
  followers.py computes pairs; responders closer than DIRECT_PX (25 px ~ 21 um) to the target can be lit
  by the spiral directly and are excluded from the phase analyses and shaded in the distance plot.
- Controls for the population responses are shuffles of the same (successful) trials, not failed trials
  (decided with the user, Dec 2026: a failed trial only missed the 95th-percentile cut-off, and the target
  may still have fired a little; failed trials pile up just below the cut-off). Distance: responder
  positions permuted within session, distances recomputed. Phase: phase labels permuted within session
  among the tuned cells, one label per cell for its roles as target and responder (null='cells'), or only
  the responders' / targets' labels. Every statistic (per target first, then over targets) is recomputed
  on each shuffle; reported as the shuffle's 95 % range, z and a two-sided permutation p (BH over bins).
  Failed trials enter only as 'clearly failed' trials (target_pct below a cut-off, e.g. 0.5), analysed
  with the same functions and shuffles via pairs_from_trials.
"""

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import era_brewer
from ceph_paths import ceph_path
import musicboxes.holography.holo_io as hio
import musicboxes.holography.holo_functions as holo

CONDITIONS = ('full', 'peri_stim', 'post_stim', 'stim_matched', 'peri_stim_success', 'stim_matched_success')
GLM_COMPARE = ('post_stim', 'stim_matched', 'stim_matched_success')     # equal amounts of data
GLM_CONTRASTS = ('stim_matched - post_stim', 'stim_matched_success - post_stim',
                 'stim_matched_success - stim_matched')
DIST_BANDS_UM = np.array([0, 21, 40, 80, 120, 160, 240, 320, 600])      # followers.DIST_BANDS_UM + near band
DIRECT_PX = 25
TRIAL_ALPHA = 0.05            # per-trial success threshold of target_responses: chance = 5 % of trials
UM_PER_PX_FALLBACK = 0.834    # holo-001 / holo-002, 512 px at zoom 1; used only if the tif header is unreadable
CACHE_VERSION = 2    # 2: positions in pairs.csv.gz, trialamp group

FACTORS = [('target_dist_centre_um', 'target distance from FOV centre'),
           ('eye_flash', 'eye flash (light delivered)'),
           ('target_to_cell_px', 'spiral to cell centre'),
           ('red_mean', 'red brightness'), ('red_contrast', 'red contrast'),
           ('green_mean', 'green brightness'), ('green_contrast', 'green contrast'),
           ('n_pix', 'mask size'),
           ('speed', 'running speed'), ('disp_train', 'displacement in train'),
           ('disp_max', 'max displacement'), ('corr_train', 'registration corr'),
           ('red_ratio', 'red F before train')]
MOTION_METRICS = [('speed', 'running speed (deg/s)'), ('disp_train', 'displacement during train (px)'),
                  ('disp_max', 'max displacement -0.5..2 s (px)'), ('corr_train', 'registration corrXY (/ median)'),
                  ('red_ratio', 'red F before train (/ median)')]

SUCC_COL, FAIL_COL = holo.ROLE_COLOURS['matched'], holo.ROLE_COLOURS['extra']
ACCENT = holo.ROLE_COLOURS['projected']


# ---------------------------------------------------------------- small helpers

def _sfx(cond):
    return '' if cond == 'full' else f'_{cond}'


def _wrap(x):
    return (np.asarray(x) + 0.5) % 1 - 0.5


def _phase_bin(phase, n_bins):
    return np.floor(np.asarray(phase, float) * n_bins).clip(0, n_bins - 1)


def _dbin(unit_bin, target_bin, n_bins):
    half = n_bins // 2
    return (np.asarray(unit_bin) - np.asarray(target_bin) + half) % n_bins - half


def _wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    nn = np.maximum(n, 1)
    centre = (k + z ** 2 / 2) / (nn + z ** 2)
    half = z * np.sqrt(k * (nn - k) / nn + z ** 2 / 4) / (nn + z ** 2)
    return np.where(n > 0, centre - half, np.nan), np.where(n > 0, centre + half, np.nan)


def _sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def _wilcoxon_p(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 6 or np.all(x == 0):
        return np.nan
    return stats.wilcoxon(x).pvalue


def _bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = holo.bh_fdr(p[ok])
    return out


def _zwithin(df, col):
    return df.groupby('session_id')[col].transform(lambda x: (x - x.mean()) / x.std())


def _permute_within(values, groups, rng):
    out = values.copy()
    for g in groups:
        out[g] = values[g][rng.permutation(len(g))]
    return out


def _kernel_curve(dphi, vals, grid, bw):
    """Gaussian-kernel mean of vals over the circular phase difference dphi, evaluated at grid."""
    k = np.exp(-_wrap(grid[:, None] - dphi[None]) ** 2 / (2 * bw ** 2)).astype(np.float32)
    return (k @ vals.astype(np.float32)) / k.sum(1)


def _despine(ax):
    ax.spines[['top', 'right']].set_visible(False)


def _save(fig, save_path):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


# saturated era_brewer colours that stay distinct on white (the pale entries of the palettes are left out)
_SESSION_PICKS = [('Lover1', 0), ('Lover1', 4), ('Showgirl2', 6), ('Showgirl2', 1), ('SpeakNow1', 3),
                  ('Lover1', 3), ('NineteenEightyNine', 1), ('Midnight2', 6), ('TaylorSwift', 2), ('Midnight2', 2)]


def session_colours(session_ids):
    """One era_brewer colour per session: up to 10 hand-picked saturated palette entries, then a continuous
    Lover2 ramp for any further sessions."""
    ids = list(session_ids)
    cols = [era_brewer.ERA_PALETTES[name]['colors'][i] for name, i in _SESSION_PICKS]
    if len(ids) > len(cols):
        cols += era_brewer.era_brew('Lover2', n=len(ids) - len(cols) + 1, brew_type='continuous')
    return dict(zip(ids, cols[:len(ids)]))


def diverging_cmap():
    """holo.colormap(): red = positive, blue = negative; used with a symmetric colour range."""
    return holo.colormap()


def collated_dir(project_root=hio.PROJECT_ROOT):
    return Path(ceph_path(project_root)) / 'analysis' / 'holography_collated'


# ---------------------------------------------------------------- discovery and status

def discover_sessions(project_root=hio.PROJECT_ROOT, exclude=(), holo_suffix='SR'):
    """One row per holo session folder BehaviourAligned_robust/sub-*/ses-holo-*: session_id
    ('<mouse>_<holo tag>'), mouse, holo_tag, source_tag (from roi_match_<source_tag>.csv; None before
    match_rois ran), date, out_dir, raw_funcimg, project_root, holo_suffix (preprocessed folder suffix,
    used only for the FOV images). exclude: session_ids to leave out."""
    root = Path(ceph_path(project_root))
    rows = []
    for out in sorted((root / 'BehaviourAligned_robust').glob('sub-*/ses-holo-*')):
        if not out.is_dir():
            continue
        mouse = out.parent.name[len('sub-'):]
        holo_tag = hio.session_label(out.name)
        sid = f'{mouse}_{holo_tag}'
        if sid in set(exclude):
            continue
        matches = sorted(out.glob('roi_match_*.csv'), key=lambda p: p.stat().st_mtime)
        date = re.search(r'_date-(\d{8})', out.name)
        if len(matches) > 1:
            print(f'{sid}: several roi_match files {[m.name for m in matches]}; using the newest')
        rows.append({'session_id': sid, 'mouse': mouse, 'holo_tag': holo_tag,
                     'source_tag': matches[-1].stem[len('roi_match_'):] if matches else None,
                     'date': date.group(1) if date else '', 'out_dir': out,
                     'raw_funcimg': root / 'rawdata' / out.parent.name / out.name / 'funcimg',
                     'project_root': root, 'holo_suffix': holo_suffix})
    cols = ['session_id', 'mouse', 'holo_tag', 'source_tag', 'date', 'out_dir', 'raw_funcimg', 'project_root',
            'holo_suffix']
    return pd.DataFrame(rows, columns=cols).sort_values(['mouse', 'date', 'holo_tag']).reset_index(drop=True)


def _gp_path(rec):
    return hio.gp_table_path(rec['mouse'], rec['source_tag'], rec['project_root']) if rec['source_tag'] else None


# step -> (files that show it was run, command); {m} mouse, {h} holo tag, {s} source tag
STEPS = [
    ('match_rois', lambda r: [Path(r['out_dir']) / f"roi_match_{r['source_tag']}.csv"] if r['source_tag'] else [None],
     'python -m musicboxes.holography.match_rois {m} {h} <source_tag>'),
    ('gp_cell_table', lambda r: [_gp_path(r)], 'python -m musicboxes.goalprogress.gp_cell_table {m} {s}'),
    ('stim_table', lambda r: [Path(r['out_dir']) / 'stim_cells.csv'], 'python -m musicboxes.holography.stim_table {m} {h} {s}'),
    ('laser_check', lambda r: [Path(r['out_dir']) / 'laser_check.csv'], 'python -m musicboxes.holography.pupil {m} {h}'),
    ('overview', lambda r: [Path(r['out_dir']) / 'target_trial_responses.csv'],
     'python -m musicboxes.holography.session_overview_holography {m} {h} {s}'),
    ('response_factors', lambda r: [Path(r['out_dir']) / 'response_factors_cells.csv',
                                    Path(r['out_dir']) / 'response_factors_trials.csv'],
     'python -m musicboxes.holography.response_factors {m} {h} {s}'),
    ('followers', lambda r: [Path(r['out_dir']) / 'follower_pairs.csv', Path(r['out_dir']) / 'follower_units.csv'],
     'python -m musicboxes.holography.followers {m} {h} {s}'),
    ('glm_coupling', lambda r: [Path(r['out_dir']) / 'glm_rsa_conditions.csv'],
     'python -m musicboxes.holography.glm_coupling {m} {h} {s}   (slow, ~30 min)'),
    ('trial_amplitudes', lambda r: [Path(r['out_dir']) / 'trial_amplitudes.npz'],
     'python -m musicboxes.holography.trial_amplitudes {m} {h} {s}   (after followers; a few min)'),
]
# collation section -> steps it needs
SECTION_NEEDS = {'1 success': ['response_factors'], '2 phase coverage': ['response_factors', 'gp_cell_table'],
                 '3 population': ['followers', 'gp_cell_table'], '3d clear failures': ['trial_amplitudes', 'gp_cell_table'],
                 '4 glm': ['glm_coupling']}


def status_table(sessions):
    """(status, todo): status has one row per session with 'yes'/'NO' per single-session step and the
    collation sections it can enter; todo lists the command for every missing step."""
    rows, todo = [], []
    for r in sessions.to_dict('records'):
        row = {'session_id': r['session_id'], 'source_tag': r['source_tag']}
        done = {}
        for name, files, cmd in STEPS:
            ok = all(f is not None and Path(f).exists() for f in files(r))
            done[name] = ok
            row[name] = 'yes' if ok else 'NO'
            if not ok:
                todo.append({'session_id': r['session_id'], 'step': name,
                             'command': cmd.format(m=r['mouse'], h=r['holo_tag'], s=r['source_tag'] or '<source_tag>')})
        row['sections'] = ', '.join(s.split()[0] for s, need in SECTION_NEEDS.items() if all(done[n] for n in need)) or '-'
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(todo, columns=['session_id', 'step', 'command'])


# ---------------------------------------------------------------- extraction and cache

def _phase_lookup(rec):
    """DataFrame indexed by source ROI (= gp_cell_table cell_id) with preferred_phase, gp_tuned: the current
    gp_cell_table.csv of the source session, else stim_cells.csv (targets only), else None."""
    gp = _gp_path(rec)
    if gp is not None and gp.exists():
        t = pd.read_csv(gp)
        return t.set_index('cell_id')[['preferred_phase', 'gp_tuned']]
    sc = Path(rec['out_dir']) / 'stim_cells.csv'
    if sc.exists():
        t = pd.read_csv(sc)
        t = t[t.condition != 'blank']
        print(f"{rec['session_id']}: no gp_cell_table.csv, target phases from stim_cells.csv; responder phases unknown")
        return t.set_index('source_roi')[['preferred_phase', 'gp_tuned']]
    return None


def _tag(df, rec):
    df = df.copy()
    for k in ('session_id', 'mouse', 'holo_tag', 'source_tag'):
        df.insert(0, k, rec[k]) if k not in df else None
    return df


def _extract_targets(rec, um):
    out = Path(rec['out_dir'])
    c = pd.read_csv(out / 'response_factors_cells.csv')
    ph = _phase_lookup(rec)
    if ph is not None:
        c = c.drop(columns=['preferred_phase', 'gp_tuned'], errors='ignore').merge(
            ph, left_on='source_roi', right_index=True, how='left')
    else:
        c['preferred_phase'], c['gp_tuned'] = np.nan, np.nan
    c['um_per_px'] = um
    c['target_dist_centre_um'] = c.target_dist_centre_px * um
    c = _tag(c, rec)
    c['tkey'] = c.session_id + ':' + c.source_roi.astype(str)
    c['nkey'] = c.mouse + '|' + c.source_tag + '|' + c.source_roi.astype(str)
    tr = _tag(pd.read_csv(out / 'response_factors_trials.csv'), rec)
    tr['tkey'] = tr.session_id + ':' + tr.source_roi.astype(str)
    return {'targets.csv': c, 'trials.csv': tr}


def _extract_pairs(rec, um):
    out = Path(rec['out_dir'])
    cols = ['trial_set', 'target_source_roi', 'unit', 'self', 'dist_px', 'n_trials', 'delta', 'z_se']
    p = pd.read_csv(out / 'follower_pairs.csv', usecols=cols)
    p = p[p.trial_set.isin(['successful', 'failed']) & ~p['self'].astype(bool)].drop(columns='self')
    u = pd.read_csv(out / 'follower_units.csv').set_index('unit')
    ph = _phase_lookup(rec)
    phase = ph.preferred_phase if ph is not None else pd.Series(dtype=float)
    p['unit_src'] = p.unit.map(u.src)
    p['unit_is_target'] = p.unit.map(u.source_roi).fillna(-1) >= 0
    p['unit_phase'] = p.unit_src.map(phase)
    p['target_phase'] = p.target_source_roi.map(phase)
    p['dist_um'] = p.dist_px * um
    p['unit_x'], p['unit_y'] = p.unit.map(u.x), p.unit.map(u.y)
    st = pd.read_csv(out / 'stim_trials.csv')
    tpos = st[~st.is_blank].drop_duplicates('source_roi').set_index('source_roi')
    p['target_x'] = p.target_source_roi.map(tpos.target_x_holo)
    p['target_y'] = p.target_source_roi.map(tpos.target_y_holo)
    p['um_per_px'] = um
    p = _tag(p, rec)
    p['tkey'] = p.session_id + ':' + p.target_source_roi.astype(str)
    return {'pairs.csv.gz': p}


def _extract_glm(rec, um):
    out = Path(rec['out_dir'])
    rsa = _tag(pd.read_csv(out / 'glm_rsa_conditions.csv'), rec)
    diffs = _tag(pd.read_csv(out / 'glm_rsa_condition_diffs.csv'), rec)
    rows = []
    for cond in CONDITIONS:
        npz, ucsv = out / f'glm_coupling{_sfx(cond)}.npz', out / f'glm_units{_sfx(cond)}.csv'
        if not (npz.exists() and ucsv.exists()):
            continue
        d = np.load(npz)
        u = pd.read_csv(ucsv)
        if not np.array_equal(u.unit.values.astype(str), d['units'].astype(str)):
            raise ValueError(f'{npz.name} and {ucsv.name} list different units')
        ph = u.phase.values.astype(float)
        tuned = np.flatnonzero(np.isfinite(ph))
        i, j = np.meshgrid(tuned, tuned, indexing='ij')
        off = i != j
        i, j = i[off], j[off]
        xy = u[['x', 'y']].values
        dist = np.hypot(*(xy[i] - xy[j]).T) * um
        for model in ('instant', 'directed'):
            b = d[f'{model}_beta'][i, j]
            ok = np.isfinite(b)
            z = (b - b[ok].mean()) / b[ok].std()
            rows.append(pd.DataFrame({'condition': cond, 'coupling': model, 'receiver': u.unit.values[i][ok],
                                      'sender': u.unit.values[j][ok], 'beta': b[ok], 'zbeta': z[ok],
                                      'phase_r': ph[i][ok], 'phase_s': ph[j][ok], 'dist_um': dist[ok]}))
    gp = _tag(pd.concat(rows, ignore_index=True), rec) if rows else pd.DataFrame()
    return {'glm_rsa.csv': rsa, 'glm_diffs.csv': diffs, 'glm_pairs.csv.gz': gp}


def _extract_trialamp(rec, um):
    out = Path(rec['out_dir'])
    d = np.load(out / 'trial_amplitudes.npz')
    t = pd.read_csv(out / 'trial_amplitudes_trials.csv')
    u = pd.read_csv(out / 'follower_units.csv')
    if not np.array_equal(d['units'].astype(str), u.unit.values.astype(str)):
        raise ValueError('trial_amplitudes.npz and follower_units.csv list different units: rerun trial_amplitudes')
    ph = _phase_lookup(rec)
    phase = ph.preferred_phase if ph is not None else pd.Series(dtype=float)
    units = pd.DataFrame({'unit': u.unit, 'unit_x': u.x, 'unit_y': u.y, 'unit_src': u.src, 'source_roi': u.source_roi,
                          'unit_is_target': u.source_roi >= 0, 'unit_phase': u.src.map(phase), 'um_per_px': um})
    t['target_phase'] = t.source_roi.map(phase)
    return {'trialamp.npz': {'A': d['A'], 'trial': d['trial']}, 'trialamp_trials.csv': t, 'trialamp_units.csv': units}


def _fov_paths(rec):
    """(plane dir, stim_cells.csv, stat_projected.npy) of a session; plane None if not found."""
    out = Path(rec['out_dir'])
    try:
        plane = hio.session_paths(rec['mouse'], rec['holo_tag'], rec['project_root'], rec.get('holo_suffix', 'SR'))['plane']
    except FileNotFoundError:
        plane = None
    return plane, out / 'stim_cells.csv', out / 'stat_projected.npy'


def _extract_fov(rec, um):
    """Mean image of the holo session and a label image of the targets' masks (source_roi + 1; 0 = none):
    the holo ROI for matched targets, the projected source mask otherwise (as response_factors.cell_mask)."""
    plane, sc_path, proj_path = _fov_paths(rec)
    mean_img = hio.load_mean_images(plane)[0].astype(np.float32)
    stat = hio.load_rois(plane)['stat']
    proj = {int(q['source_roi']): q for q in np.load(proj_path, allow_pickle=True)} if proj_path.exists() else {}
    sc = pd.read_csv(sc_path)
    labels = np.zeros(mean_img.shape, np.int32)
    for c in sc[sc.condition != 'blank'].itertuples():
        m = stat[int(c.holo_roi)] if c.status == 'matched' else proj.get(int(c.source_roi))
        if m is not None:
            labels[m['ypix'], m['xpix']] = int(c.source_roi) + 1
    return {'fov.npz': {'mean_img': mean_img, 'labels': labels}}


def _group_inputs(rec):
    """group -> (required inputs, optional inputs), each a list of paths."""
    out = Path(rec['out_dir'])
    gp = _gp_path(rec)
    plane, sc, proj = _fov_paths(rec)
    glm_files = [out / f'glm_coupling{_sfx(c)}.npz' for c in CONDITIONS] + \
                [out / f'glm_units{_sfx(c)}.csv' for c in CONDITIONS]
    return {
        'targets': ([out / 'response_factors_cells.csv', out / 'response_factors_trials.csv'],
                    [gp, out / 'stim_cells.csv']),
        'pairs': ([out / 'follower_pairs.csv', out / 'follower_units.csv', out / 'stim_trials.csv'],
                  [gp, out / 'stim_cells.csv']),
        'trialamp': ([out / 'trial_amplitudes.npz', out / 'trial_amplitudes_trials.csv', out / 'follower_units.csv'],
                     [gp, out / 'stim_cells.csv']),
        'glm': ([out / 'glm_rsa_conditions.csv', out / 'glm_rsa_condition_diffs.csv'], glm_files),
        'fov': ([sc, plane / 'stat.npy' if plane else Path('/nonexistent'), plane / 'ops.npy' if plane else Path('/nonexistent')],
                [proj]),
    }


EXTRACT = {'targets': _extract_targets, 'pairs': _extract_pairs, 'glm': _extract_glm, 'trialamp': _extract_trialamp,
           'fov': _extract_fov}
GROUP_FILES = {'targets': ['targets.csv', 'trials.csv'], 'pairs': ['pairs.csv.gz'],
               'trialamp': ['trialamp.npz', 'trialamp_trials.csv', 'trialamp_units.csv'], 'fov': ['fov.npz'],
               'glm': ['glm_rsa.csv', 'glm_diffs.csv', 'glm_pairs.csv.gz']}


def _fingerprint(paths):
    fp = {'version': CACHE_VERSION, 'files': {}}
    for p in paths:
        if p is not None and Path(p).exists():
            st = Path(p).stat()
            fp['files'][str(p)] = [round(st.st_mtime, 3), st.st_size]
    return fp


def _um_per_px(rec, meta):
    if 'um_per_px' in meta:
        return meta['um_per_px']
    try:
        um = hio.um_per_pixel(rec['raw_funcimg'])
        meta['um_per_px_source'] = 'tif header'
    except Exception as e:                      # raw tif missing or unreadable over the share
        um = UM_PER_PX_FALLBACK
        meta['um_per_px_source'] = f'fallback ({type(e).__name__})'
        print(f"{rec['session_id']}: pixel size from tif failed ({e}); using {um} um/px")
    meta['um_per_px'] = um
    return um


def collate_session(rec, cache_root, force=False):
    """Extract (or reuse) the cached tables of one session. Returns {group: 'cached' | 'extracted' |
    'missing inputs'}. A group whose inputs disappeared has its cache files removed."""
    cdir = Path(cache_root) / rec['session_id']
    cdir.mkdir(parents=True, exist_ok=True)
    fp_path = cdir / 'fingerprint.json'
    old = json.loads(fp_path.read_text()) if fp_path.exists() else {}
    meta = old.get('meta', {})
    new, report = {'meta': meta}, {}
    for group, (req, opt) in _group_inputs(rec).items():
        if not all(Path(p).exists() for p in req):
            for f in GROUP_FILES[group]:
                (cdir / f).unlink(missing_ok=True)
            report[group] = 'missing inputs'
            continue
        fp = _fingerprint(req + opt)
        if not force and old.get(group) == fp and all((cdir / f).exists() for f in GROUP_FILES[group]):
            new[group], report[group] = fp, 'cached'
            continue
        tables = EXTRACT[group](rec, _um_per_px(rec, meta))
        for name, df in tables.items():
            if name.endswith('.npz'):
                np.savez_compressed(cdir / name, **df)
            else:
                df.to_csv(cdir / name, index=False)
        new[group], report[group] = fp, 'extracted'
    fp_path.write_text(json.dumps(new, indent=1))
    return report


def collate_all(sessions, cache_root, force=()):
    """collate_session for every session; force: session_ids (or 'all') to re-extract. A session that
    fails (e.g. the share dropped) is reported and skipped, the others go on."""
    rows = []
    for rec in sessions.to_dict('records'):
        f = force == 'all' or rec['session_id'] in set(force)
        try:
            rep = collate_session(rec, cache_root, force=f)
        except Exception as e:
            rep = {g: f'ERROR {type(e).__name__}: {e}' for g in EXTRACT}
        rows.append({'session_id': rec['session_id'], **rep})
    return pd.DataFrame(rows)


def load_all(sessions, cache_root):
    """dict of concatenated cached tables over the given sessions: targets, trials, pairs, glm_rsa,
    glm_diffs, glm_pairs (empty DataFrames when no session has them), and trialamp: {session_id: dict(A,
    trials, units, mouse, um_per_px)} for the sessions with trial_amplitudes (see pairs_from_trials)."""
    names = {'targets': 'targets.csv', 'trials': 'trials.csv', 'pairs': 'pairs.csv.gz',
             'glm_rsa': 'glm_rsa.csv', 'glm_diffs': 'glm_diffs.csv', 'glm_pairs': 'glm_pairs.csv.gz'}
    data = {}
    for key, fname in names.items():
        parts = []
        for sid in sessions.session_id:
            p = Path(cache_root) / sid / fname
            if p.exists() and p.stat().st_size > 1:
                df = pd.read_csv(p, dtype={'mouse': str})
                if len(df):
                    parts.append(df)
        data[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    data['trialamp'] = {}
    for r in sessions.itertuples():
        cdir = Path(cache_root) / r.session_id
        if all((cdir / f).exists() for f in GROUP_FILES['trialamp']):
            u = pd.read_csv(cdir / 'trialamp_units.csv')
            data['trialamp'][r.session_id] = {'A': np.load(cdir / 'trialamp.npz')['A'], 'mouse': r.mouse,
                                              'trials': pd.read_csv(cdir / 'trialamp_trials.csv'), 'units': u,
                                              'um_per_px': float(u.um_per_px.iloc[0])}
    data['fov'] = {}
    for r in sessions.itertuples():
        f = Path(cache_root) / r.session_id / 'fov.npz'
        if f.exists():
            d = np.load(f)
            data['fov'][r.session_id] = {'mean_img': d['mean_img'], 'labels': d['labels']}
    return data


def counts(data):
    """Sessions, mice and targets entering each part of the collation."""
    rows = []
    for key in ('targets', 'pairs', 'glm_rsa'):
        d = data[key]
        if d.empty:
            rows.append({'table': key, 'n_sessions': 0, 'n_mice': 0})
            continue
        row = {'table': key, 'n_sessions': d.session_id.nunique(), 'n_mice': d.mouse.nunique(),
               'sessions': ', '.join(sorted(d.session_id.unique()))}
        if key == 'targets':
            ok = d[d.n_trials > 0]
            row.update(n_targets=len(ok), n_tuned_targets=int(ok.preferred_phase.notna().sum()),
                       n_unique_neurons=ok.nkey.nunique())
        if key == 'pairs':
            row.update(n_targets=d[d.trial_set == 'successful'].tkey.nunique())
        rows.append(row)
    rows.append({'table': 'trialamp', 'n_sessions': len(data['trialamp']),
                 'n_mice': len({d['mouse'] for d in data['trialamp'].values()}),
                 'sessions': ', '.join(sorted(data['trialamp']))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 1. stimulation success

def _ok_targets(targets):
    t = targets[targets.n_trials > 0].copy()
    t['n_success'] = t.n_success.astype(int)
    t['n_trials'] = t.n_trials.astype(int)
    t['eye_flash_z'] = _zwithin(t, 'eye_flash')
    return t


def success_table(targets, min_success=4):
    """Per session (and pooled): targets with a trace, trials per target, responsive (FDR) and reliable
    (>= min_success successful trials) targets, median success fraction and the chance expectation."""
    t = _ok_targets(targets)
    rows = []
    for sid, g in list(t.groupby('session_id', sort=False)) + [('all', t)]:
        n, k = len(g), int((g.n_success >= min_success).sum())
        lo, hi = _wilson(k, n)
        rows.append({'session_id': sid, 'mouse': g.mouse.iloc[0] if sid != 'all' else f'{g.mouse.nunique()} mice',
                     'n_targets': n, 'median_trials': g.n_trials.median(),
                     'n_responsive': int(g.responsive.astype(bool).sum()), 'n_reliable': k,
                     'frac_reliable': k / n if n else np.nan, 'ci_lo': float(lo), 'ci_hi': float(hi),
                     'median_frac_success': g.frac_success.median(),
                     'chance_reliable': stats.binom.sf(min_success - 1, int(g.n_trials.median()), TRIAL_ALPHA)})
    return pd.DataFrame(rows)


def _binned(x, y, edges):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.digitize(x[ok], edges) - 1
    centres = (edges[:-1] + edges[1:]) / 2
    m = np.array([y[ok][idx == b].mean() if (idx == b).sum() >= 3 else np.nan for b in range(len(centres))])
    s = np.array([_sem(y[ok][idx == b]) if (idx == b).sum() >= 3 else np.nan for b in range(len(centres))])
    return centres, m, s


def plot_success_overview(targets, min_success=4, save_path=None):
    """Distribution of successful trials per target, reliable fraction per session, and success against the
    two strongest single-session factors (distance from the FOV centre, eye flash)."""
    t = _ok_targets(targets)
    sids = list(dict.fromkeys(t.session_id))
    scol = session_colours(sids)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))

    ax = axes[0]
    nmax = int(t.n_trials.max())
    k = np.arange(nmax + 1)
    for sid in sids:
        g = t[t.session_id == sid]
        h = np.bincount(g.n_success, minlength=nmax + 1) / len(g)
        ax.step(k, h, where='mid', color=scol[sid], lw=1.6, label=f'{sid} (n={len(g)})')
    ax.plot(k, stats.binom.pmf(k, int(t.n_trials.median()), TRIAL_ALPHA), 'k--', lw=1, label='chance')
    ax.axvline(min_success - 0.5, color='0.6', lw=0.8, ls=':')
    ax.set_xlabel('successful trials per target')
    ax.set_ylabel('fraction of targets')
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)

    ax = axes[1]
    tab = success_table(targets, min_success)
    x = np.arange(len(tab))
    cols = [scol.get(s, '0.3') for s in tab.session_id]
    ax.bar(x, tab.frac_reliable, color=cols, width=0.7)
    ax.errorbar(x, tab.frac_reliable, yerr=[tab.frac_reliable - tab.ci_lo, tab.ci_hi - tab.frac_reliable],
                fmt='none', ecolor='k', lw=1, capsize=2)
    for xi, r in zip(x, tab.itertuples()):
        ax.text(xi, r.ci_hi + 0.02, f'{r.n_reliable}/{r.n_targets}', ha='center', fontsize=7)
    ax.axhline(tab.chance_reliable.iloc[-1], color='k', ls='--', lw=0.8)
    ax.set_xticks(x, tab.session_id, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(f'fraction of targets with >= {min_success} successful trials')
    ax.set_ylim(0, 1.05)
    ax.set_title('dashed: chance', fontsize=8)
    _despine(ax)

    for ax, col, xlabel, edges in ((axes[2], 'target_dist_centre_um', 'target distance from FOV centre (um)',
                                    np.arange(0, 340, 40)),
                                   (axes[3], 'eye_flash_z', 'eye flash (z within session)', np.arange(-3, 3.5, 0.75))):
        for sid in sids:
            g = t[t.session_id == sid]
            ax.scatter(g[col], g.frac_success, s=10, color=scol[sid], alpha=0.6, lw=0)
        c, m, s = _binned(t[col], t.frac_success, edges)
        ax.errorbar(c, m, s, color='k', lw=1.6, capsize=2)
        ok = t[[col, 'frac_success']].dropna()
        if len(ok) > 5:
            # within-session ranks so differences between sessions do not drive the correlation
            r = stats.pearsonr(ok.join(t.session_id).groupby('session_id')[col].rank(pct=True),
                               ok.join(t.session_id).groupby('session_id').frac_success.rank(pct=True))
            ax.set_title(f'within-session rank r = {r.statistic:.2f} (n = {len(ok)})', fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('fraction of successful trials')
        _despine(ax)
    fig.suptitle('Stimulation success across sessions (black: binned mean +- sem over targets)')
    fig.tight_layout()
    return _save(fig, save_path)


def factor_correlations(targets, factors=FACTORS, outcome='n_success', n_perm=2000, seed=0):
    """Spearman correlation of each per-target factor with the outcome, per session and pooled.
    Pooled: Pearson r of within-session percentile ranks (a within-session Spearman that weights sessions
    by their number of targets), p from shuffling the outcome within session; BH over factors."""
    t = _ok_targets(targets)
    rng = np.random.default_rng(seed)
    rows = []
    for f, label in factors:
        if f not in t or t[f].notna().sum() < 6:
            continue
        for sid, g in t.groupby('session_id', sort=False):
            g = g[[f, outcome]].dropna()
            if len(g) >= 6 and g[f].nunique() > 1:
                r = stats.spearmanr(g[f], g[outcome])
                rows.append({'factor': f, 'label': label, 'session_id': sid, 'rho': r.statistic, 'p': r.pvalue, 'n': len(g)})
        d = t[['session_id', f, outcome]].dropna()
        d = d[d.groupby('session_id')[f].transform('nunique') > 1]
        if len(d) < 6:
            continue
        x = d.groupby('session_id')[f].rank(pct=True).values
        y = d.groupby('session_id')[outcome].rank(pct=True).values
        x, y = x - x.mean(), y - y.mean()
        obs = (x @ y) / np.sqrt((x @ x) * (y @ y))
        groups = [np.flatnonzero(d.session_id.values == s) for s in d.session_id.unique()]
        null = np.array([(x @ _permute_within(y, groups, rng)) for _ in range(n_perm)]) / np.sqrt((x @ x) * (y @ y))
        rows.append({'factor': f, 'label': label, 'session_id': 'pooled', 'rho': obs,
                     'p': (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + n_perm), 'n': len(d)})
    tab = pd.DataFrame(rows)
    tab['q'] = np.nan
    pooled = tab.session_id == 'pooled'
    tab.loc[pooled, 'q'] = _bh(tab.p[pooled])
    return tab


def plot_factor_correlations(tab, outcome='n_success', save_path=None):
    m = tab.pivot(index='label', columns='session_id', values='rho')
    order = [l for _, l in FACTORS if l in m.index]
    cols = [c for c in dict.fromkeys(tab.session_id) if c != 'pooled'] + ['pooled']
    m = m.loc[order, [c for c in cols if c in m.columns]]
    p = tab.pivot(index='label', columns='session_id', values='p').reindex_like(m)
    q = tab[tab.session_id == 'pooled'].set_index('label').q.reindex(m.index)
    fig, ax = plt.subplots(figsize=(1.3 * m.shape[1] + 4, 0.42 * m.shape[0] + 1.8))
    im = ax.imshow(m.values, cmap=diverging_cmap(), vmin=-0.8, vmax=0.8, aspect='auto')
    for (i, j), v in np.ndenumerate(m.values):
        if np.isfinite(v):
            star = ''
            if m.columns[j] == 'pooled':
                star = '*' if q.iloc[i] < 0.05 else ''
            elif p.values[i, j] < 0.05:
                star = '+'
            ax.text(j, i, f'{v:.2f}{star}', ha='center', va='center', fontsize=7)
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=8)
    ax.axvline(m.shape[1] - 1.5, color='k', lw=1)
    fig.colorbar(im, ax=ax, label=f'Spearman rho with {outcome}')
    ax.set_title('Per-target factors vs stimulation success\n(+: session p < 0.05; *: pooled within-session '
                 'permutation, BH q < 0.05)', fontsize=9)
    fig.tight_layout()
    return _save(fig, save_path)


def success_glm(targets, predictors=('dist_centre_z', 'eye_flash_z', 'projected', 'red_contrast_z')):
    """Per-target binomial regression of the success fraction (weights = trials), quasi-binomial scale
    (targets differ beyond binomial noise), with a session term when there are several sessions.
    dist_centre_z: distance from the FOV centre, z-scored over all targets (coef per pooled SD, SD in um in
    attrs); eye_flash_z, red_contrast_z: z within session (their scale differs between sessions);
    projected: 1 for targets without a suite2p ROI (trace from the projected source mask).
    Predictors with more than half the values missing are dropped (reported in attrs)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    t = _ok_targets(targets)
    t['dist_centre_z'] = (t.target_dist_centre_um - t.target_dist_centre_um.mean()) / t.target_dist_centre_um.std()
    t['red_contrast_z'] = _zwithin(t, 'red_contrast')
    t['projected'] = (t.status == 'projected').astype(int)
    preds = [p for p in predictors if t[p].notna().mean() > 0.5 and t[p].nunique() > 1]
    dropped = [p for p in predictors if p not in preds]
    d = t.dropna(subset=preds + ['frac_success'])
    formula = 'frac_success ~ ' + ' + '.join(preds) + (' + C(session_id)' if d.session_id.nunique() > 1 else '')
    fit = smf.glm(formula, d, family=sm.families.Binomial(), var_weights=d.n_trials).fit(scale='X2')
    keep = [k for k in fit.params.index if not k.startswith('C(session_id)')]
    res = pd.DataFrame({'coef': fit.params[keep], 'se': fit.bse[keep], 'z': fit.tvalues[keep],
                        'p': fit.pvalues[keep], 'odds_ratio': np.exp(fit.params[keep])})
    res.attrs.update(n_targets=len(d), n_sessions=d.session_id.nunique(), dispersion=fit.scale, dropped=dropped,
                     dist_sd_um=t.target_dist_centre_um.std(), formula=formula)
    return res


def motion_paired(trials, metrics=MOTION_METRICS):
    """Mixed targets (some successful, some failed trials): per target the mean of each motion metric on
    successful and on failed trials. Returns (per_target long table, stats per metric: Wilcoxon of the
    paired difference over all targets, and how many sessions show a positive median difference)."""
    tr = trials.copy()
    tr['success'] = tr.success.astype(bool)
    ns = tr.groupby('tkey').success.agg(['sum', 'count'])
    mixed = ns.index[(ns['sum'] > 0) & (ns['sum'] < ns['count'])]
    tr = tr[tr.tkey.isin(mixed)]
    tr['outcome'] = np.where(tr.success, 'successful', 'failed')
    per = tr.groupby(['session_id', 'tkey', 'outcome'])[[m for m, _ in metrics if m in tr]].mean().reset_index()
    rows = []
    for m, label in metrics:
        if m not in per:
            continue
        w = per.pivot(index=['session_id', 'tkey'], columns='outcome', values=m).dropna()
        if w.empty or 'successful' not in w or 'failed' not in w:
            continue
        diff = w.successful - w.failed
        by_s = diff.groupby(level='session_id').median()
        rows.append({'metric': m, 'label': label, 'n_targets': len(diff), 'mean_failed': w.failed.mean(),
                     'mean_successful': w.successful.mean(), 'median_diff': diff.median(), 'p_wilcoxon': _wilcoxon_p(diff),
                     'sessions_diff_pos': int((by_s > 0).sum()), 'n_sessions': len(by_s)})
    return per, pd.DataFrame(rows)


def adaptation(trials):
    """Per target with >= 1 success: slope of response amplitude over repeats (dF/F per repeat, linear fit).
    Returns (slopes per target, success fraction per session x repeat)."""
    tr = trials.copy()
    tr['success'] = tr.success.astype(bool)
    has = tr.groupby('tkey').success.transform('any')
    rows = []
    for (sid, key), g in tr[has].groupby(['session_id', 'tkey']):
        g = g.dropna(subset=['amp'])
        if len(g) >= 4 and g.rep.nunique() > 2:
            rows.append({'session_id': sid, 'tkey': key, 'slope': np.polyfit(g.rep, g.amp, 1)[0]})
    slopes = pd.DataFrame(rows)
    frac = tr.groupby(['session_id', 'rep']).success.mean().reset_index()
    return slopes, frac


def plot_motion_adaptation(trials, save_path=None):
    per, mst = motion_paired(trials)
    slopes, frac = adaptation(trials)
    sids = list(dict.fromkeys(trials.session_id))
    scol = session_colours(sids)
    metrics = [m for m, _ in MOTION_METRICS if m in per]
    fig, axes = plt.subplots(1, len(metrics) + 2, figsize=(3.6 * (len(metrics) + 2), 3.9))
    for ax, m in zip(axes, metrics):
        w = per.pivot(index=['session_id', 'tkey'], columns='outcome', values=m).dropna().reset_index()
        for sid in sids:
            g = w[w.session_id == sid]
            ax.scatter(g.failed, g.successful, s=10, color=scol[sid], alpha=0.7, lw=0, label=sid)
        lim = [np.nanmin(w[['failed', 'successful']].values), np.nanmax(w[['failed', 'successful']].values)] if len(w) else [0, 1]
        ax.plot(lim, lim, 'k-', lw=0.6)
        r = mst.set_index('metric').loc[m] if m in set(mst.metric) else None
        ax.set_title(dict(MOTION_METRICS)[m] + (f'\nn={r.n_targets}, Wilcoxon p={r.p_wilcoxon:.2g}' if r is not None else ''),
                     fontsize=8)
        ax.set_xlabel('failed trials')
        ax.set_ylabel('successful trials')
        _despine(ax)
    axes[0].legend(frameon=False, fontsize=6)
    ax = axes[len(metrics)]
    for sid in sids:
        g = frac[frac.session_id == sid]
        ax.plot(g.rep, g.success, '-o', ms=3, color=scol[sid], label=sid)
    ax.set_xlabel('repeat')
    ax.set_ylabel('fraction of successful trials')
    _despine(ax)
    ax = axes[len(metrics) + 1]
    if len(slopes):
        lim = np.nanpercentile(np.abs(slopes.slope), 98)
        bins = np.linspace(-lim, lim, 25)
        ax.hist([slopes.slope[slopes.session_id == s] for s in sids], bins=bins, stacked=True,
                color=[scol[s] for s in sids])
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(f'adaptation slope, median {slopes.slope.median():.4f}\nWilcoxon p = {_wilcoxon_p(slopes.slope):.2g}',
                     fontsize=8)
    ax.set_xlabel('response slope (dF/F per repeat)')
    ax.set_ylabel('targets')
    _despine(ax)
    fig.suptitle('Brain motion in successful vs failed trials (mixed targets; one point per target), and adaptation')
    fig.tight_layout()
    return _save(fig, save_path)


def repeated_targets(targets, min_success=4):
    """Neurons targeted in more than one holo session (same mouse, source session and source ROI).
    Returns (wide table: one row per neuron, n_success per session; summary: reliable in all / some / none)."""
    t = _ok_targets(targets)
    multi = t.groupby('nkey').session_id.nunique()
    t = t[t.nkey.isin(multi.index[multi > 1])]
    if t.empty:
        return pd.DataFrame(), pd.DataFrame()
    wide = t.pivot_table(index='nkey', columns='holo_tag', values='n_success')
    wide.insert(0, 'preferred_phase', t.groupby('nkey').preferred_phase.first())
    wide = wide.reset_index()
    rel = t.assign(rel=t.n_success >= min_success).groupby('nkey').rel.agg(['sum', 'count'])
    summ = pd.Series({'neurons targeted more than once': len(rel),
                      'reliable in every session': int((rel['sum'] == rel['count']).sum()),
                      'reliable in some sessions': int(((rel['sum'] > 0) & (rel['sum'] < rel['count'])).sum()),
                      'reliable in none': int((rel['sum'] == 0).sum())}).to_frame('n')
    tags = [c for c in wide.columns if c not in ('nkey', 'preferred_phase')]
    if len(tags) >= 2:
        both = wide[tags[:2]].dropna()
        if len(both) > 5:
            r = stats.spearmanr(both[tags[0]], both[tags[1]])
            summ.attrs['spearman'] = (tags[0], tags[1], r.statistic, r.pvalue, len(both))
    return wide, summ


def fit_hotspots(targets, col='amp_mean'):
    """Per session the response hotspot of response_factors.fit_power_centre (isotropic 2D Gaussian of the
    target's mean response against target position; in-sample, so for locating, not testing). Adds the
    hotspot's distance from the FOV centre (px and um) and, per target, the distance to its session's
    hotspot. Returns (hotspots table, targets with dist_hotspot_um)."""
    from musicboxes.holography.response_factors import fit_power_centre
    t = _ok_targets(targets)
    rows = []
    for sid, g in t.groupby('session_id', sort=False):
        try:
            f = fit_power_centre(g, col)
        except RuntimeError:
            f = dict(x0=np.nan, y0=np.nan, sigma=np.nan, A=np.nan, c=np.nan)
        um = g.um_per_px.iloc[0]
        rows.append({'session_id': sid, 'mouse': g.mouse.iloc[0], 'x0': f['x0'], 'y0': f['y0'],
                     'sigma_um': abs(f['sigma']) * um, 'A': f['A'], 'c': f['c'],
                     'offset_x_um': (f['x0'] - hio.FOV_CENTRE) * um, 'offset_y_um': (f['y0'] - hio.FOV_CENTRE) * um,
                     'dist_centre_um': np.hypot(f['x0'] - hio.FOV_CENTRE, f['y0'] - hio.FOV_CENTRE) * um, 'n_targets': len(g)})
    hs = pd.DataFrame(rows)
    h = hs.set_index('session_id')
    t['dist_hotspot_um'] = np.hypot(t.x_target - t.session_id.map(h.x0), t.y_target - t.session_id.map(h.y0)) * t.um_per_px
    for sid, g in t.groupby('session_id', sort=False):
        for d, k in (('target_dist_centre_um', 'rho_centre'), ('dist_hotspot_um', 'rho_hotspot')):
            hs.loc[hs.session_id == sid, k] = stats.spearmanr(g[d], g.n_success, nan_policy='omit').statistic
    return hs, t


def _fov_fill(labels, roi_values, cmap, norm):
    """RGBA image: every target mask (labels = source_roi + 1) filled with cmap(norm(value))."""
    lut = np.zeros((labels.max() + 1, 4))
    for roi, v in roi_values.items():
        if np.isfinite(v) and roi + 1 < len(lut):
            lut[int(roi) + 1] = cmap(norm(v), alpha=0.85)
    return lut[labels]


def plot_fov_sessions(fov, targets, hotspots, save_path=None):
    """One row per session: mean image with every target's mask filled by its number of successful trials,
    the FOV centre (x) and the session's response hotspot (* and dashed circle = sigma); the same map
    filled by the eye flash; success against distance from the FOV centre and from the hotspot."""
    from matplotlib.colors import Normalize
    t = targets
    sids = [s for s in dict.fromkeys(t.session_id) if s in fov]
    cmap = holo.colormap()
    fig, axes = plt.subplots(len(sids), 3, figsize=(19, 6 * len(sids)), squeeze=False,
                             gridspec_kw={'width_ratios': [1.15, 1.15, 1]})
    h = hotspots.set_index('session_id')
    for i, sid in enumerate(sids):
        g = t[t.session_id == sid]
        img, lab = fov[sid]['mean_img'], fov[sid]['labels']
        hx, hy, sig = h.loc[sid, 'x0'], h.loc[sid, 'y0'], h.loc[sid, 'sigma_um'] / g.um_per_px.iloc[0]
        lo, hi = np.nanpercentile(g.eye_flash, [2, 98]) if g.eye_flash.notna().any() else (0, 1)
        for ax, col, norm, clab in ((axes[i, 0], 'n_success', Normalize(0, int(g.n_trials.max())), 'successful trials'),
                                    (axes[i, 1], 'eye_flash', Normalize(lo, hi), 'eye flash (light delivered)')):
            ax.imshow(img, cmap='gray', clim=holo.display_range(img))
            ax.imshow(_fov_fill(lab, dict(zip(g.source_roi, g[col])), cmap, norm))
            ax.plot(img.shape[1] / 2, img.shape[0] / 2, 'x', color='w', ms=10, mew=2)
            if np.isfinite(hx):
                ax.plot(hx, hy, '*', color='w', ms=16, mec='k')
                ax.add_patch(plt.Circle((hx, hy), sig, fill=False, color='w', ls='--', lw=1.2))
            ax.set_xlim(0, img.shape[1])
            ax.set_ylim(img.shape[0], 0)
            ax.set_axis_off()
            fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, fraction=0.04, label=clab)
        r = h.loc[sid]
        axes[i, 0].set_title(f"{sid}: targets by successful trials\nhotspot {r.dist_centre_um:.0f} um from centre "
                             f"(dx {r.offset_x_um:+.0f}, dy {r.offset_y_um:+.0f} um), sigma {r.sigma_um:.0f} um", fontsize=10)
        axes[i, 1].set_title(f'{sid}: targets by eye flash (no neural data)', fontsize=10)
        ax = axes[i, 2]
        for d, c, k in (('target_dist_centre_um', ACCENT, 'rho_centre'), ('dist_hotspot_um', SUCC_COL, 'rho_hotspot')):
            lab_ = 'FOV centre' if d.startswith('target') else 'hotspot (in-sample)'
            ax.scatter(g[d], g.frac_success, s=14, color=c, alpha=0.7, lw=0, label=f'{lab_}: rho = {r[k]:.2f}')
            cc, m, s = _binned(g[d], g.frac_success, np.arange(0, 340, 40))
            ax.plot(cc, m, '-', color=c, lw=2)
        ax.set_xlabel('target distance (um)')
        ax.set_ylabel('fraction of successful trials')
        ax.legend(frameon=False, fontsize=8)
        _despine(ax)
    fig.suptitle('Where in the FOV does stimulation work? (x = FOV centre; * and dashed circle = response hotspot, '
                 'Gaussian fit of response vs target position, centre +- sigma)', y=1.0)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_hotspots(hotspots, targets, save_path=None):
    """All sessions' hotspots on one FOV frame (same 512 px FOV coordinates), with their sigma circles and
    each session's targets as dots."""
    sids = list(hotspots.session_id)
    scol = session_colours(sids)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for r in hotspots.itertuples():
        g = targets[targets.session_id == r.session_id]
        um = g.um_per_px.iloc[0]
        ax.scatter(g.x_target, g.y_target, s=8, color=scol[r.session_id], alpha=0.35, lw=0)
        if np.isfinite(r.x0):
            ax.plot(r.x0, r.y0, '*', ms=18, color=scol[r.session_id], mec='k',
                    label=f'{r.session_id}: ({r.offset_x_um:+.0f}, {r.offset_y_um:+.0f}) um, sigma {r.sigma_um:.0f} um')
            ax.add_patch(plt.Circle((r.x0, r.y0), r.sigma_um / um, fill=False, color=scol[r.session_id], ls='--', lw=1.5))
    ax.plot(hio.FOV_CENTRE, hio.FOV_CENTRE, 'kx', ms=12, mew=2, label='FOV centre')
    ax.set_xlim(0, 2 * hio.FOV_CENTRE)
    ax.set_ylim(2 * hio.FOV_CENTRE, 0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (px)')
    ax.set_ylabel('y (px)')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax.set_title('Response hotspots of all sessions (dots: targets; offsets from the FOV centre)', fontsize=10)
    fig.tight_layout()
    return _save(fig, save_path)



# ---------------------------------------------------------------- 2. reliable targets per phase bin

def phase_coverage(targets, n_bins=6, min_success=4, n_perm=10000, seed=0):
    """GP-tuned targets with a trace, binned by preferred phase. Returns (pooled per-bin table, bin x
    session table of reliable counts, tuned targets). Test of 'reliability depends on phase': chi-square
    of the bin x reliable table, null from shuffling the reliable labels within session."""
    from scipy.stats import chi2_contingency
    t = _ok_targets(targets)
    t = t[t.preferred_phase.notna()].copy()
    t['bin'] = _phase_bin(t.preferred_phase, n_bins).astype(int)
    t['reliable'] = t.n_success >= min_success
    edges = np.linspace(0, 1, n_bins + 1)
    rel, b = t.reliable.values, t.bin.values

    def stat(r):
        tab = np.array([np.bincount(b[r], minlength=n_bins), np.bincount(b[~r], minlength=n_bins)])
        tab = tab[:, tab.sum(0) > 0]
        return chi2_contingency(tab, correction=False)[0] if tab.shape[1] > 1 and tab.sum(1).all() else 0.0

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(t.session_id.values == s) for s in t.session_id.unique()]
    obs = stat(rel)
    null = np.array([stat(_permute_within(rel, groups, rng)) for _ in range(n_perm)])
    n_all, n_rel = np.bincount(b, minlength=n_bins), np.bincount(b[rel], minlength=n_bins)
    lo, hi = _wilson(n_rel, n_all)
    summary = pd.DataFrame({'bin': np.arange(n_bins), 'bin_lo': edges[:-1], 'bin_hi': edges[1:],
                            'n_targeted': n_all, 'n_reliable': n_rel,
                            'frac_reliable': np.where(n_all > 0, n_rel / np.maximum(n_all, 1), np.nan),
                            'ci_lo': lo, 'ci_hi': hi})
    summary.attrs.update(chi2=obs, p_perm=(1 + (null >= obs).sum()) / (n_perm + 1),
                         n_untuned=int(_ok_targets(targets).preferred_phase.isna().sum()),
                         frac_all=rel.mean() if len(rel) else np.nan)
    by_session = (t.pivot_table(index='bin', columns='session_id', values='reliable', aggfunc='sum')
                  .reindex(range(n_bins)).fillna(0).astype(int))
    targeted = (t.pivot_table(index='bin', columns='session_id', values='reliable', aggfunc='count')
                .reindex(range(n_bins)).fillna(0).astype(int))
    by_session = by_session.join(targeted, rsuffix=' targeted')
    return summary, by_session, t


def plot_phase_coverage(summary, tuned, min_success=4, save_path=None):
    n_bins = len(summary)
    sids = list(dict.fromkeys(tuned.session_id))
    scol = session_colours(sids)
    centres = (summary.bin_lo + summary.bin_hi).values / 2
    width = 1 / n_bins
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.bar(centres, summary.n_targeted, width * 0.9, facecolor='none', edgecolor='0.5', lw=1, label='targeted')
    bottom = np.zeros(n_bins)
    for sid in sids:
        g = tuned[(tuned.session_id == sid) & tuned.reliable]
        n = np.bincount(g.bin, minlength=n_bins)
        ax.bar(centres, n, width * 0.9, bottom=bottom, color=scol[sid], label=f'{sid} reliable')
        bottom += n
    ax.set_xlabel('preferred goal-progress phase (source session)')
    ax.set_ylabel('targets')
    ax.set_xlim(0, 1)
    ax.yaxis.get_major_locator().set_params(integer=True)
    a = summary.attrs
    ax.set_title(f'{int(summary.n_reliable.sum())}/{int(summary.n_targeted.sum())} tuned targets with >= {min_success} '
                 f'successful trials; {int((summary.n_reliable > 0).sum())}/{n_bins} bins covered'
                 + (f"\n({a['n_untuned']} targets without a preferred phase not shown)" if a.get('n_untuned') else ''),
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)
    ax = axes[1]
    f = summary.frac_reliable.values
    has = summary.n_targeted.values > 0
    ax.bar(centres, f, width * 0.9, color=SUCC_COL, alpha=0.85)
    ax.errorbar(centres[has], f[has], yerr=[f[has] - summary.ci_lo.values[has], summary.ci_hi.values[has] - f[has]],
                fmt='none', ecolor='k', lw=1, capsize=2)
    ax.axhline(a['frac_all'], color=ACCENT, ls='--', lw=1)
    for c, n in zip(centres, summary.n_targeted):
        ax.text(c, 1.02, str(n), ha='center', va='bottom', fontsize=7, color='0.4')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel('preferred goal-progress phase (source session)')
    ax.set_ylabel(f'fraction of targets with >= {min_success} successful trials')
    ax.set_title(f"reliability vs phase: chi2 = {a['chi2']:.1f}, permutation (within session) p = {a['p_perm']:.2g}\n"
                 f"dashed: all tuned targets ({a['frac_all']:.2f}); grey numbers: targets per bin", fontsize=9, loc='left')
    _despine(ax)
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------- 3. population responses
#
# Controls are shuffles of the same trials, not other trials: the statistic is recomputed with responder
# positions (distance) or phase labels (phase) permuted within session, so the null keeps every response
# value, every target and the number of pairs, and only breaks the link to distance or phase.

TRIALSET_COL = {'successful': SUCC_COL, 'clear_failed': FAIL_COL}


def _with_val(pairs, measure, trial_set='successful'):
    p = pairs[pairs.trial_set == trial_set] if trial_set else pairs
    p = p.copy()
    p['val'] = p[measure].astype(float)
    return p[np.isfinite(p.val)].reset_index(drop=True)


def _first_of(codes):
    return pd.Series(np.arange(len(codes))).groupby(codes).first().values


def _target_means(tcode, n_t, cat, n_cat, vals):
    """(n_t, n_cat) mean of vals per target x category; cat < 0 is ignored; NaN where empty."""
    ok = cat >= 0
    k = tcode[ok] * n_cat + cat[ok]
    s = np.bincount(k, vals[ok], n_t * n_cat)
    c = np.bincount(k, minlength=n_t * n_cat)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan).reshape(n_t, n_cat)


def _colmean(per, rows=None):
    m = per if rows is None else per[rows]
    n = np.isfinite(m).sum(0)
    return np.where(n > 0, np.nansum(m, 0) / np.maximum(n, 1), np.nan)


def _null_summary(obs, null):
    """Null mean, 2.5 / 97.5 percentiles, z = (obs - null mean) / null SD, and the two-sided permutation p
    (null values at least as far from the null mean as the observed value)."""
    null = np.asarray(null, float)
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        centre, sd = np.nanmean(null, 0), np.nanstd(null, 0)
        lo, hi = np.nanpercentile(null, [2.5, 97.5], axis=0)
        p = (1 + np.sum(np.abs(null - centre) >= np.abs(obs - centre), 0)) / (1 + len(null))
        z = (obs - centre) / sd
    return centre, lo, hi, z, np.where(np.isfinite(obs), p, np.nan)


def _omnibus_p(obs, null):
    """Does the profile deviate from the null anywhere? Sum of squared z over bins, against the same
    statistic of every shuffle (with the shuffles' own mean and SD)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        c, s = np.nanmean(null, 0), np.nanstd(null, 0)
        T = np.nansum(((obs - c) / s) ** 2)
        Tn = np.nansum(((null - c) / s) ** 2, 1)
    return (1 + np.sum(Tn >= T)) / (1 + len(Tn))


def distance_profile(pairs, measure='delta', bands=DIST_BANDS_UM, trial_set='successful', n_perm=1000, seed=0):
    """Response of all units by distance from the target, on one trial set ('successful' by default).

    Per target the mean response of the units in each distance band, then the mean +- sem over targets
    (and per session). Null: responder positions permuted within session (each unit takes another unit's
    position, the same one for every target) and distances recomputed: targets, responses and the spatial
    layout of cell positions stay, only which response sits at which distance is shuffled. Per band: null
    mean and 95 % range, z, two-sided permutation p, BH over bands. The first band (< 21 um) holds cells the
    spiral can light directly. Returns dict(summ, by_s, trial_set, measure, bands)."""
    p = _with_val(pairs, measure, trial_set)
    nb = len(bands) - 1
    tcode, tkeys = pd.factorize(p.tkey)
    n_t = len(tkeys)
    sess_t = p.session_id.values[_first_of(tcode)]
    sids = list(pd.unique(sess_t))
    ucode, ukeys = pd.factorize(p.session_id + '|' + p.unit)
    fu = _first_of(ucode)
    ux, uy, usess = p.unit_x.values[fu], p.unit_y.values[fu], p.session_id.values[fu]
    groups = [np.flatnonzero(usess == s) for s in pd.unique(usess)]
    tx, ty, um, vals = p.target_x.values, p.target_y.values, p.um_per_px.values, p.val.values

    def stat(x, y):
        band = np.digitize(np.hypot(x[ucode] - tx, y[ucode] - ty) * um, bands) - 1
        band[(band < 0) | (band >= nb)] = -1
        per = _target_means(tcode, n_t, band, nb, vals)
        return per, _colmean(per), np.array([_colmean(per, sess_t == s) for s in sids])

    per, obs, obs_s = stat(ux, uy)
    rng = np.random.default_rng(seed)
    null, null_s = [], []
    idx = np.arange(len(ux))
    for _ in range(n_perm):
        pi = _permute_within(idx, groups, rng)
        _, a, b = stat(ux[pi], uy[pi])
        null.append(a)
        null_s.append(b)
    c, lo, hi, z, pv = _null_summary(obs, null)
    summ = pd.DataFrame({'band': np.arange(nb), 'band_lo': bands[:-1], 'band_hi': bands[1:],
                         'n_targets': np.isfinite(per).sum(0), 'mean': obs, 'sem': [_sem(per[:, b]) for b in range(nb)],
                         'null_mean': c, 'null_lo': lo, 'null_hi': hi, 'z': z, 'p': pv, 'q': _bh(pv)})
    cs, los, his, zs, ps = _null_summary(obs_s, null_s)
    by_s = pd.concat([pd.DataFrame({'session_id': s, 'band': np.arange(nb), 'mean': obs_s[i], 'null_mean': cs[i],
                                    'null_lo': los[i], 'null_hi': his[i], 'z': zs[i], 'p': ps[i]})
                      for i, s in enumerate(sids)], ignore_index=True)
    return {'summ': summ, 'by_s': by_s, 'trial_set': trial_set, 'measure': measure, 'bands': bands,
            'n_targets': n_t, 'n_sessions': len(sids)}


def _ylabel(measure):
    return 'delta dF/F vs blank' if measure == 'delta' else 'z_se vs blank'


def _null_band(ax, x, lo, hi, centre, label='shuffled (95 %)'):
    ax.fill_between(x, lo, hi, color='0.86', lw=0, label=label, zorder=0)
    ax.plot(x, centre, color='0.55', lw=1, ls='--', zorder=1)


def _z_panel(ax, x, z, by_s, key, scol, xlabel):
    for sid, g in by_s.groupby('session_id', sort=False):
        ax.plot(g[key], g.z, '-', color=scol[sid], lw=1, alpha=0.85, label=sid)
    ax.plot(x, z, 'k-o', lw=2, ms=4, label='pooled')
    for y in (-1.96, 1.96):
        ax.axhline(y, color='0.6', lw=0.8, ls=':')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('z vs shuffle  ((observed - shuffle mean) / shuffle SD)')
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)


def plot_distance_profile(res, save_path=None):
    summ, by_s, bands = res['summ'], res['by_s'], res['bands']
    nb = len(bands) - 1
    x = np.arange(nb)
    labels = [f'{bands[i]:.0f}-{bands[i + 1]:.0f}' for i in range(nb)]
    scol = session_colours(list(dict.fromkeys(by_s.session_id)))
    col = TRIALSET_COL.get(res['trial_set'], SUCC_COL)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    _null_band(ax, x, summ.null_lo, summ.null_hi, summ.null_mean, 'responder positions shuffled (95 %)')
    for sid, g in by_s.groupby('session_id', sort=False):
        ax.plot(g.band, g['mean'], '-', color=scol[sid], lw=1, alpha=0.85, label=sid)
    ax.errorbar(summ.band, summ['mean'], summ['sem'], color=col, lw=2.2, capsize=2, label=f"{res['trial_set']} (pooled)")
    for r in summ[summ.q < 0.05].itertuples():
        ax.text(r.band, r.mean + r.sem, '*', color=col, ha='center', fontsize=11)
    ax.axvspan(-0.5, 0.5, color='0.93', zorder=-1)
    ax.text(0, ax.get_ylim()[1], 'near target\n(direct light)', ha='center', va='top', fontsize=7, color='0.4')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(x, labels, rotation=30)
    ax.set_xlabel('distance from target (um)')
    ax.set_ylabel(f"{_ylabel(res['measure'])} (mean over units, then targets)")
    ax.set_title(f"{res['n_targets']} targets, {res['n_sessions']} sessions; *: differs from shuffle (BH q < 0.05)", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)
    _z_panel(axes[1], summ.band, summ.z, by_s, 'band', scol, 'distance from target (um)')
    axes[1].set_xticks(x, labels, rotation=30)
    axes[1].axvspan(-0.5, 0.5, color='0.93', zorder=-1)
    axes[1].set_title('dotted: |z| = 1.96; per session against its own shuffles', fontsize=9)
    fig.suptitle(f"Population response by distance from the stimulated target ({res['trial_set']} trials)")
    fig.tight_layout()
    return _save(fig, save_path)


def _phase_setup(pairs, measure, trial_set, direct_px, n_bins):
    """Tuned target x tuned responder pairs (>= direct_px) with one phase label per cell (session x source
    ROI): responders via unit_src, targets via target_source_roi, so a target that is also a responder of
    other targets carries the same label in both roles, also after shuffling."""
    p = _with_val(pairs, measure, trial_set)
    p = p[p.target_phase.notna() & p.unit_phase.notna() & (p.dist_px >= direct_px)].reset_index(drop=True)
    ukey = p.session_id + '|' + p.unit_src.astype(int).astype(str)
    tkey = p.session_id + '|' + p.target_source_roi.astype(int).astype(str)
    codes, cells = pd.factorize(pd.concat([ukey, tkey], ignore_index=True))
    uc, tc = codes[:len(p)], codes[len(p):]
    phase = np.full(len(cells), np.nan)
    phase[uc], phase[tc] = p.unit_phase.values, p.target_phase.values
    csess = np.array([c.split('|')[0] for c in cells])
    tcode, tkeys = pd.factorize(p.tkey)
    sess_t = p.session_id.values[_first_of(tcode)]
    return {'p': p, 'uc': uc, 'tc': tc, 'phase': phase, 'groups': [np.flatnonzero(csess == s) for s in pd.unique(csess)],
            'tcode': tcode, 'n_t': len(tkeys), 'tc_t': tc[_first_of(tcode)], 'sess_t': sess_t,
            'sids': list(pd.unique(sess_t)), 'vals': p.val.values, 'n_bins': n_bins}


def _shuffled_phases(S, rng, null):
    """Phase per cell after shuffling within session. null: 'cells' (one permutation of all tuned cells'
    labels, used for targets and responders alike), 'responders' (only the responders' labels shuffled),
    'targets' (only the targets')."""
    perm = _permute_within(S['phase'], S['groups'], rng)
    up = perm if null in ('cells', 'responders') else S['phase']
    tp = perm if null in ('cells', 'targets') else S['phase']
    return up, tp


def phase_distance_profile(pairs, n_bins=6, measure='delta', trial_set='successful', direct_px=DIRECT_PX,
                           n_perm=1000, null='cells', kernel_bw=0.05, seed=0):
    """Response of tuned cells (>= direct_px from the target) by circular phase-bin difference (responder -
    target), per target then mean +- sem over targets, and a kernel-smoothed curve over the continuous
    phase difference (pairs pooled). Null: phase labels shuffled within session (see _shuffled_phases);
    per bin null range, z, two-sided p (BH over bins); omnibus p (sum of squared z over bins).
    Returns dict(summ, by_s, curve, p_omnibus, ...)."""
    S = _phase_setup(pairs, measure, trial_set, direct_px, n_bins)
    half = n_bins // 2
    grid = np.linspace(-0.5, 0.5, 101)

    def stat(cell_u, cell_t, curve=True):
        uph, tph = cell_u[S['uc']], cell_t[S['tc']]
        db = (_dbin(_phase_bin(uph, n_bins), _phase_bin(tph, n_bins), n_bins) + half).astype(int)
        per = _target_means(S['tcode'], S['n_t'], db, n_bins, S['vals'])
        cv = _kernel_curve(_wrap(uph - tph), S['vals'], grid, kernel_bw) if curve else None
        return per, _colmean(per), np.array([_colmean(per, S['sess_t'] == s) for s in S['sids']]), cv

    per, obs, obs_s, cv = stat(S['phase'], S['phase'])
    rng = np.random.default_rng(seed)
    null_m, null_s, null_c = [], [], []
    for _ in range(n_perm):
        _, a, b, c = stat(*_shuffled_phases(S, rng, null))
        null_m.append(a)
        null_s.append(b)
        null_c.append(c)
    dbins = np.arange(n_bins) - half
    c, lo, hi, z, pv = _null_summary(obs, null_m)
    summ = pd.DataFrame({'dbin': dbins, 'n_targets': np.isfinite(per).sum(0), 'mean': obs,
                         'sem': [_sem(per[:, b]) for b in range(n_bins)], 'null_mean': c, 'null_lo': lo, 'null_hi': hi,
                         'z': z, 'p': pv, 'q': _bh(pv)})
    cs, los, his, zs, ps = _null_summary(obs_s, null_s)
    by_s = pd.concat([pd.DataFrame({'session_id': s, 'dbin': dbins, 'mean': obs_s[i], 'null_mean': cs[i],
                                    'null_lo': los[i], 'null_hi': his[i], 'z': zs[i], 'p': ps[i]})
                      for i, s in enumerate(S['sids'])], ignore_index=True)
    cc, clo, chi, _, _ = _null_summary(cv, null_c)
    return {'summ': summ, 'by_s': by_s, 'p_omnibus': _omnibus_p(obs, np.array(null_m)),
            'curve': {'grid': grid, 'obs': cv, 'null_mean': cc, 'null_lo': clo, 'null_hi': chi},
            'trial_set': trial_set, 'measure': measure, 'null': null, 'n_bins': n_bins,
            'n_targets': S['n_t'], 'n_sessions': len(S['sids'])}


def plot_phase_distance(res, save_path=None):
    summ, by_s, curve = res['summ'], res['by_s'], res['curve']
    scol = session_colours(list(dict.fromkeys(by_s.session_id)))
    col = TRIALSET_COL.get(res['trial_set'], SUCC_COL)
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.6))
    ax = axes[0]
    _null_band(ax, summ.dbin, summ.null_lo, summ.null_hi, summ.null_mean, 'phases shuffled (95 %)')
    for sid, g in by_s.groupby('session_id', sort=False):
        ax.plot(g.dbin, g['mean'], '-', color=scol[sid], lw=1, alpha=0.85, label=sid)
    ax.errorbar(summ.dbin, summ['mean'], summ['sem'], color=col, lw=2.2, capsize=2, marker='o', ms=4,
                label=f"{res['trial_set']} (pooled)")
    for r in summ[summ.q < 0.05].itertuples():
        ax.text(r.dbin, r.mean + r.sem, '*', color=col, ha='center', fontsize=11)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('phase-bin difference (responder - target)')
    ax.set_ylabel(f"{_ylabel(res['measure'])} (per target, then mean)")
    ax.set_title(f"{res['n_bins']} bins, {res['n_targets']} targets; any deviation from shuffle: p = {res['p_omnibus']:.2g}",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)
    _z_panel(axes[1], summ.dbin, summ.z, by_s, 'dbin', scol, 'phase-bin difference (responder - target)')
    axes[1].set_title('dotted: |z| = 1.96; per session against its own shuffles', fontsize=9)
    ax = axes[2]
    g = curve['grid']
    _null_band(ax, g, curve['null_lo'], curve['null_hi'], curve['null_mean'], 'phases shuffled (95 %)')
    ax.plot(g, curve['obs'], color=col, lw=2, label=res['trial_set'])
    ax.axhline(0, color='k', lw=0.6)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('phase(responder) - phase(target)')
    ax.set_ylabel(f"{_ylabel(res['measure'])} (kernel mean over pairs)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title('continuous phase difference', fontsize=9)
    _despine(ax)
    fig.suptitle(f"Population response by goal-progress phase distance from the target ({res['trial_set']} trials; "
                 f"tuned cells >= 21 um away; shuffle: {res['null']})")
    fig.tight_layout()
    return _save(fig, save_path)


def _rows_by_bin(per, tbin_t, n_bins):
    M = np.full((n_bins, n_bins), np.nan)
    for b in range(n_bins):
        if (tbin_t == b).any():
            M[b] = _colmean(per, tbin_t == b)
    return M


def phase_matrix(pairs, n_bins=6, measure='delta', trial_set='successful', direct_px=DIRECT_PX, n_perm=1000,
                 null='cells', seed=0):
    """Absolute phase-bin matrix: rows = target phase bin, columns = responder phase bin; entry = mean over the
    row's targets of the target's mean response of the responders in that column bin. Null: phase labels
    shuffled within session (_shuffled_phases; with 'cells' targets change rows too). Per entry: null mean,
    z, two-sided p, BH over the matrix. Diagonal statistic: per target, the same-bin response minus the mean
    of its other bins, averaged over targets, against the same statistic under shuffling."""
    S = _phase_setup(pairs, measure, trial_set, direct_px, n_bins)

    def stat(cell_u, cell_t):
        ub = _phase_bin(cell_u[S['uc']], n_bins).astype(int)
        tbin_t = _phase_bin(cell_t[S['tc_t']], n_bins).astype(int)
        per = _target_means(S['tcode'], S['n_t'], ub, n_bins, S['vals'])
        same = per[np.arange(S['n_t']), tbin_t]
        cnt = np.isfinite(per).sum(1) - np.isfinite(same)
        other = np.where(cnt > 0, (np.nansum(per, 1) - np.nan_to_num(same)) / np.maximum(cnt, 1), np.nan)
        d = same - other
        return per, tbin_t, _rows_by_bin(per, tbin_t, n_bins), np.nanmean(d), d

    per, tbin_t, M, dstat, d = stat(S['phase'], S['phase'])
    rng = np.random.default_rng(seed)
    null_M, null_d = [], []
    for _ in range(n_perm):
        _, _, m, ds, _ = stat(*_shuffled_phases(S, rng, null))
        null_M.append(m)
        null_d.append(ds)
    c, lo, hi, z, pv = _null_summary(M, null_M)
    q = _bh(pv.ravel()).reshape(pv.shape)
    dc, dlo, dhi, dz, dp = _null_summary(np.array(dstat), np.array(null_d))
    n_targets = np.array([[np.isfinite(per[tbin_t == b, u]).sum() for u in range(n_bins)] for b in range(n_bins)])
    diag = pd.DataFrame([{'trial_set': trial_set, 'n_targets': int(np.isfinite(d).sum()), 'same_minus_other': dstat,
                          'sem': _sem(d), 'null_mean': dc, 'null_lo': dlo, 'null_hi': dhi, 'z': dz, 'p': dp}])
    return {'mean': M, 'null_mean': c, 'z': z, 'p': pv, 'q': q, 'n_targets': n_targets, 'diag': diag,
            'n_bins': n_bins, 'trial_set': trial_set, 'measure': measure, 'null': null}


def plot_phase_matrix(res, save_path=None):
    n = res['n_bins']
    edges = np.linspace(0, 1, n + 1)
    labels = [f'{edges[i]:.2f}-{edges[i + 1]:.2f}' for i in range(n)]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    panels = (('mean', res['mean'], np.nanpercentile(np.abs(res['mean']), 98), res['measure'], 'mean response'),
              ('z', res['z'], max(3, np.nanmax(np.abs(res['z']))), 'z vs shuffle', 'z vs shuffled phases'))
    for ax, (key, M, lim, clab, title) in zip(axes, panels):
        im = ax.imshow(M, cmap=diverging_cmap(), vmin=-lim, vmax=lim)
        for (i, j), v in np.ndenumerate(M):
            if np.isfinite(v):
                sig = res['q'][i, j] < 0.05
                ax.text(j, i, (f'{v:.3f}' if key == 'mean' else f'{v:.1f}') + ('*' if sig else ''), ha='center',
                        va='center', fontsize=7, fontweight='bold' if sig else 'normal')
                if sig:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='k', lw=1.5))
        ax.set_xticks(range(n), labels, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(n), [f'{l} (n={res["n_targets"][i].max()})' for i, l in enumerate(labels)], fontsize=7)
        ax.set_xlabel('responder preferred phase')
        ax.set_ylabel('target preferred phase (n targets)')
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, label=clab)
    dg = res['diag'].iloc[0]
    fig.suptitle(f"{res['trial_set']} trials: target phase bin x responder phase bin (tuned cells >= 21 um); "
                 f"*: differs from shuffle (BH q < 0.05)\nsame bin - other bins: {dg.same_minus_other:.4f} "
                 f"(shuffle {dg.null_lo:.4f} to {dg.null_hi:.4f}, p = {dg.p:.2g})", fontsize=10)
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------- 3d. trial-level pairs (any trial subset)

def pairs_from_trials(trialamp, select, name='custom', null_exclude_s=8, min_trials=3, min_null=8):
    """Recompute the follower pair table for any subset of target trials from the per-trial amplitudes
    (trial_amplitudes.py), exactly as followers.follower_stats does for its successful / failed sets:
    own trials = the selected trials of the target; null = the unit's blank trials (incl. laser-off blanks)
    not starting within null_exclude_s after one of the target's trials; delta = mean own - mean null,
    z_se = Welch t; pairs with < min_trials own or < min_null null values, and the target itself, dropped.
    trialamp: load_all(...)['trialamp']; select: function(trials table) -> boolean mask of usable trials.
    Returns a table with the columns of the cached pairs, trial_set = name."""
    out = []
    for sid, d in trialamp.items():
        A, t, u = d['A'], d['trials'], d['units']
        blank = t.is_blank.values.astype(bool)
        sel = np.asarray(select(t), bool) & ~blank
        onset = t.onset_time.values
        unit_of_source = {int(r): i for i, r in enumerate(u.source_roi) if r >= 0}
        for roi, g in t[~blank].groupby('source_roi'):
            in_cond = (t.source_roi == roi).values
            own = in_cond & sel
            if own.sum() < min_trials:
                continue
            dt = onset[:, None] - onset[in_cond][None]
            nullm = blank & ~((dt > 0) & (dt <= null_exclude_s)).any(1)
            ao, an = A[:, own].astype(float), A[:, nullm].astype(float)
            no, nn = np.isfinite(ao).sum(1), np.isfinite(an).sum(1)
            with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mo, mn = np.nanmean(ao, 1), np.nanmean(an, 1)
                vo, vn = np.nanvar(ao, 1, ddof=1) / no, np.nanvar(an, 1, ddof=1) / nn
            keep = (no >= min_trials) & (nn >= min_null)
            if int(roi) in unit_of_source:
                keep[unit_of_source[int(roi)]] = False
            r0 = g.iloc[0]
            dist = np.hypot(u.unit_x.values - r0.target_x_holo, u.unit_y.values - r0.target_y_holo)
            out.append(pd.DataFrame({
                'session_id': sid, 'mouse': d['mouse'], 'trial_set': name, 'target_source_roi': int(roi),
                'unit': u.unit.values[keep], 'dist_px': dist[keep], 'dist_um': dist[keep] * d['um_per_px'],
                'n_trials': no[keep], 'delta': (mo - mn)[keep], 'z_se': ((mo - mn) / np.sqrt(vo + vn))[keep],
                'unit_src': u.unit_src.values[keep], 'unit_is_target': u.unit_is_target.values[keep],
                'unit_phase': u.unit_phase.values[keep], 'target_phase': r0.target_phase,
                'unit_x': u.unit_x.values[keep], 'unit_y': u.unit_y.values[keep],
                'target_x': r0.target_x_holo, 'target_y': r0.target_y_holo, 'um_per_px': d['um_per_px'],
                'tkey': f'{sid}:{int(roi)}'}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def failed_trial_distribution(trialamp, clear_fail_pct=0.5, min_trials=3, save_path=None):
    """How far below the success cut-off the failed trials are: histogram of target_pct (percentile of the
    trial's target response within the target's own null; success = above ~0.95) per session, and how many
    targets keep >= min_trials trials below clear_fail_pct. Returns (fig, table per session)."""
    sids = list(trialamp)
    scol = session_colours(sids)
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    bins = np.linspace(0, 1, 41)
    for sid in sids:
        t = trialamp[sid]['trials']
        f = t[~t.is_blank.astype(bool) & t.success.eq(False)]
        ax.hist(f.target_pct, bins=bins, histtype='step', lw=1.5, color=scol[sid], density=True, label=sid)
        clear = f[f.target_pct < clear_fail_pct]
        n_t = int((clear.groupby('source_roi').size() >= min_trials).sum())
        rows.append({'session_id': sid, 'failed_trials': len(f), 'clear_failed_trials': len(clear),
                     'frac_clear': len(clear) / max(len(f), 1), f'targets_with_>={min_trials}_clear': n_t})
    ax.axvline(clear_fail_pct, color='k', ls='--', lw=1)
    ax.axvline(0.95, color='0.5', ls=':', lw=1)
    ax.set_xlabel("percentile of the target's response within its own null")
    ax.set_ylabel('density of failed trials')
    ax.set_title(f'dashed: clear-failure cut-off ({clear_fail_pct}); dotted: success cut-off (0.95)', fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. GLM coupling

def _stouffer(effect, p):
    """Signed Stouffer combination of two-sided per-session p values."""
    effect, p = np.asarray(effect, float), np.clip(np.asarray(p, float), 1e-12, 1)
    ok = np.isfinite(effect) & np.isfinite(p)
    if not ok.any():
        return np.nan, np.nan
    z = np.sign(effect[ok]) * stats.norm.isf(p[ok] / 2)
    Z = z.sum() / np.sqrt(ok.sum())
    return Z, 2 * stats.norm.sf(abs(Z))


def _combine(g, value):
    Z, pz = _stouffer(g[value], g.p_perm)
    k = len(g)
    npos = int((g[value] > 0).sum())
    return pd.Series({'n_sessions': int(k), 'mean': g[value].mean(), 'sem': _sem(g[value]), 'n_positive': npos,
                      'n_sig_sessions': int((g.p_perm < 0.05).sum()),
                      'sign_p': stats.binomtest(npos, k).pvalue if k else np.nan, 'stouffer_Z': Z, 'stouffer_p': pz})


def glm_summary(glm_rsa, conditions=GLM_COMPARE):
    """Per coupling model x RSA model x condition: mean coefficient over sessions, how many sessions are
    positive / significant, sign test, and the signed Stouffer combination of the sessions' permutation p."""
    d = glm_rsa[glm_rsa.condition.isin(conditions)]
    s = d.groupby(['coupling', 'model', 'condition']).apply(_combine, value='coef', include_groups=False).reset_index()
    s[['n_sessions', 'n_positive', 'n_sig_sessions']] = s[['n_sessions', 'n_positive', 'n_sig_sessions']].astype(int)
    s['condition'] = pd.Categorical(s.condition, list(conditions), ordered=True)
    return s.sort_values(['coupling', 'model', 'condition']).reset_index(drop=True)


def glm_contrast_summary(glm_diffs, contrasts=GLM_CONTRASTS):
    """The same combination for the paired condition differences of glm_rsa_condition_diffs.csv."""
    d = glm_diffs[glm_diffs.contrast.isin(contrasts)]
    s = d.groupby(['coupling', 'model', 'contrast']).apply(_combine, value='diff', include_groups=False).reset_index()
    s[['n_sessions', 'n_positive', 'n_sig_sessions']] = s[['n_sessions', 'n_positive', 'n_sig_sessions']].astype(int)
    s['contrast'] = pd.Categorical(s.contrast, list(contrasts), ordered=True)
    return s.sort_values(['coupling', 'model', 'contrast']).reset_index(drop=True)


def plot_glm_rsa(glm_rsa, summary, conditions=GLM_COMPARE, models=('phase_similarity', 'proximity'), save_path=None):
    couplings = list(dict.fromkeys(glm_rsa.coupling))
    sids = list(dict.fromkeys(glm_rsa.session_id))
    scol = session_colours(sids)
    fig, axes = plt.subplots(len(models), len(couplings), figsize=(6.5 * len(couplings), 4.2 * len(models)), squeeze=False)
    off = (np.arange(len(sids)) - (len(sids) - 1) / 2) * 0.08
    for i, model in enumerate(models):
        for j, cp in enumerate(couplings):
            ax = axes[i, j]
            for k, sid in enumerate(sids):
                g = glm_rsa[(glm_rsa.session_id == sid) & (glm_rsa.coupling == cp) & (glm_rsa.model == model)
                            ].set_index('condition').reindex(conditions)
                x = np.arange(len(conditions)) + off[k]
                ax.vlines(x, g.null_lo, g.null_hi, color='0.82', lw=5)
                ax.plot(x, g.coef, '-o', color=scol[sid], ms=5, lw=1.2, label=sid)
            s = summary[(summary.coupling == cp) & (summary.model == model)].set_index('condition').reindex(conditions)
            ax.errorbar(np.arange(len(conditions)), s['mean'], s['sem'], color='k', marker='D', ms=6, lw=2,
                        capsize=3, label='mean over sessions')
            for x, r in enumerate(s.itertuples()):
                if np.isfinite(r.stouffer_p):
                    ax.text(x, ax.get_ylim()[0], f'Z={r.stouffer_Z:.1f}\np={r.stouffer_p:.2g}', ha='center', va='bottom',
                            fontsize=7)
            ax.axhline(0, color='k', lw=0.6)
            ax.set_xticks(range(len(conditions)), conditions, fontsize=8)
            ax.set_ylabel(f'RSA coefficient: {model}')
            ax.set_title(f"'{cp}' coupling (grey: each session's shuffle 95 %)", fontsize=9)
            _despine(ax)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle('Coupling structure in spontaneous activity (post_stim) vs around stimulation (equal data amounts); '
                 'Z, p: Stouffer over sessions')
    fig.tight_layout()
    return _save(fig, save_path)


def plot_glm_contrasts(glm_diffs, csum, contrasts=GLM_CONTRASTS, models=('phase_similarity', 'proximity'), save_path=None):
    couplings = list(dict.fromkeys(glm_diffs.coupling))
    sids = list(dict.fromkeys(glm_diffs.session_id))
    scol = session_colours(sids)
    fig, axes = plt.subplots(len(models), len(couplings), figsize=(6.5 * len(couplings), 4 * len(models)), squeeze=False)
    off = (np.arange(len(sids)) - (len(sids) - 1) / 2) * 0.08
    for i, model in enumerate(models):
        for j, cp in enumerate(couplings):
            ax = axes[i, j]
            for k, sid in enumerate(sids):
                g = glm_diffs[(glm_diffs.session_id == sid) & (glm_diffs.coupling == cp) & (glm_diffs.model == model)
                              ].set_index('contrast').reindex(contrasts)
                x = np.arange(len(contrasts)) + off[k]
                ax.scatter(x, g['diff'], color=scol[sid], s=28, zorder=3, label=sid,
                           edgecolors=['k' if p < 0.05 else 'none' for p in g.p_perm.fillna(1)])
            s = csum[(csum.coupling == cp) & (csum.model == model)].set_index('contrast').reindex(contrasts)
            ax.errorbar(np.arange(len(contrasts)), s['mean'], s['sem'], color='k', marker='D', ms=6, lw=0, elinewidth=2,
                        capsize=3)
            for x, r in enumerate(s.itertuples()):
                if np.isfinite(r.stouffer_p):
                    ax.text(x + 0.12, r.mean, f'Z={r.stouffer_Z:.1f}, p={r.stouffer_p:.2g}', fontsize=7, va='center')
            ax.axhline(0, color='k', lw=0.6)
            ax.set_xticks(range(len(contrasts)), [c.replace(' - ', '\n- ') for c in contrasts], fontsize=7)
            ax.set_ylabel(f'difference in {model} coefficient')
            ax.set_title(f"'{cp}' coupling (black edge: session p < 0.05)", fontsize=9)
            _despine(ax)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle('Does stimulation change the coupling structure? Paired condition differences per session')
    fig.tight_layout()
    return _save(fig, save_path)


def glm_phase_curves(glm_pairs, conditions=GLM_COMPARE, kernel_bw=0.05):
    """Kernel mean of zbeta against phase(receiver) - phase(sender), per session x condition x coupling.
    Returns a long table (session_id, condition, coupling, dphi, zbeta)."""
    grid = np.linspace(-0.5, 0.5, 101)
    rows = []
    for (sid, cond, cp), g in glm_pairs[glm_pairs.condition.isin(conditions)].groupby(['session_id', 'condition', 'coupling']):
        c = _kernel_curve(_wrap(g.phase_r.values - g.phase_s.values), g.zbeta.values, grid, kernel_bw)
        rows.append(pd.DataFrame({'session_id': sid, 'condition': cond, 'coupling': cp, 'dphi': grid, 'zbeta': c}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def glm_phase_matrix(glm_pairs, n_bins=6, conditions=GLM_COMPARE):
    """Mean zbeta per sender phase bin x receiver phase bin, per session, then averaged over sessions.
    Returns {(coupling, condition): (n_bins, n_bins) array} (rows: sender bin, columns: receiver bin)."""
    out = {}
    d = glm_pairs[glm_pairs.condition.isin(conditions)].copy()
    d['sb'] = _phase_bin(d.phase_s, n_bins).astype(int)
    d['rb'] = _phase_bin(d.phase_r, n_bins).astype(int)
    for (cp, cond), g in d.groupby(['coupling', 'condition']):
        per_s = [s.pivot_table(index='sb', columns='rb', values='zbeta', aggfunc='mean')
                 .reindex(index=range(n_bins), columns=range(n_bins)).values for _, s in g.groupby('session_id')]
        out[(cp, cond)] = np.nanmean(np.array(per_s), 0)
    return out


def plot_glm_phase(curves, mats, conditions=GLM_COMPARE, n_bins=6, save_path=None):
    couplings = list(dict.fromkeys(curves.coupling))
    ccol = dict(zip(conditions, era_brewer.era_brew('Lover1', n=max(len(conditions), 2), brew_type='continuous')))
    ncol = 1 + len(conditions) + 1
    fig, axes = plt.subplots(len(couplings), ncol, figsize=(4.4 * ncol, 4 * len(couplings)), squeeze=False)
    edges = np.linspace(0, 1, n_bins + 1)
    labels = [f'{edges[i]:.2f}' for i in range(n_bins)]
    lim = np.nanmax([np.nanmax(np.abs(m)) for m in mats.values()]) if mats else 1
    for i, cp in enumerate(couplings):
        ax = axes[i, 0]
        for cond in conditions:
            g = curves[(curves.coupling == cp) & (curves.condition == cond)]
            if g.empty:
                continue
            w = g.pivot(index='dphi', columns='session_id', values='zbeta')
            m, s = w.mean(1), w.std(1) / np.sqrt(w.shape[1]) if w.shape[1] > 1 else 0 * w.mean(1)
            ax.plot(w.index, m, color=ccol[cond], lw=2, label=f'{cond} ({w.shape[1]} sessions)')
            ax.fill_between(w.index, m - s, m + s, color=ccol[cond], alpha=0.25, lw=0)
        ax.axhline(0, color='k', lw=0.6)
        ax.axvline(0, color='k', lw=0.6)
        ax.set_xlabel('phase(receiver) - phase(sender)')
        ax.set_ylabel('beta, z within condition (mean +- sem over sessions)')
        ax.set_title(f"'{cp}' coupling", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        _despine(ax)
        for j, cond in enumerate(list(conditions) + ['diff']):
            ax = axes[i, 1 + j]
            if cond == 'diff':
                a, b = (cp, 'stim_matched'), (cp, 'post_stim')
                if a not in mats or b not in mats:
                    ax.axis('off')
                    continue
                M, title = mats[a] - mats[b], 'stim_matched - post_stim'
            else:
                if (cp, cond) not in mats:
                    ax.axis('off')
                    continue
                M, title = mats[(cp, cond)], cond
            im = ax.imshow(M, cmap=diverging_cmap(), vmin=-lim, vmax=lim)
            ax.set_xticks(range(n_bins), labels, fontsize=7)
            ax.set_yticks(range(n_bins), labels, fontsize=7)
            ax.set_xlabel('receiver phase bin')
            ax.set_ylabel('sender phase bin')
            ax.set_title(f'{cp}: {title}', fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle('Coupling weight by goal-progress phase, pooled over sessions (beta z-scored within session and condition)')
    fig.tight_layout()
    return _save(fig, save_path)

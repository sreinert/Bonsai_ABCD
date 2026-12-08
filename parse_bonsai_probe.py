"""Probe-session add-on to parse_bonsai_functions: per-session summaries that stay correct on probe laps.

Probe sessions
--------------
In probe sessions (e.g. cohort3 sub-001, 6LM085-6LM116, 2026-02-19 to 2026-04-01) ses_settings['trial'] is a
list of trial types, each {'probability': p, 'trial': {'landmarks': [...], ...}}. Trial type 0 is the standard
corridor (p = 0.7-0.8). The others swap the order of two landmarks, e.g. the B goal and the distractor after it.
Every lap Bonsai draws one trial type.

Why a separate module
---------------------
parse_bonsai_functions works on these sessions as far as landmark *identity* goes: find_targets_distractors
and calc_hit_fa take the identity of every visited landmark from the logged odour. Several functions
downstream, however, assume that every lap has trial type 0's order:
  - calc_stable_conditional_matrix (behind calc_stable_seq_fraction, the learning-curve performance) builds
    the landmark sequence by tiling trial type 0's positions, so transitions on probe laps are attributed to
    the wrong landmark.
  - give_state_id tests whether the goal at trial type 0's position was rewarded. On a probe lap where that
    goal moved, it reads the wrong landmark and the lap-state sequence can go wrong.
  - binary_licks / rewarded_all reshaped to (lap, corridor position) mix landmarks across lap types when
    averaged (e.g. plot_polar_licks_per_state).
  - identify_probe_laps labels laps that match no trial type (the incomplete last lap) as type 0.
The functions here fix these points without changing parse_bonsai_functions, whose regular session
summaries (Learning_curve_SW.ipynb) must stay as they are.

Conventions
-----------
- Landmark identity ('lm_id'): find_targets_distractors' coding. Goals in reward-sequence order are 0..n_goals-1
  (A, B, C, ...), then the distractors sorted by odour name.
- Canonical position: the corridor position of a landmark in trial type 0. Arrays called *_canonical are
  (lap, canonical position): column k always holds the landmark that sits at position k in the standard
  corridor, whatever the order on that lap was. On standard laps they equal the positional arrays. Goal
  indices from parse_stable_goal_ids (positions in trial type 0) therefore index the canonical columns.
- Lap types: index into ses_settings['trial']. 0 = standard, >0 = probe, -1 = lap whose landmark sequence
  matches no trial type: the incomplete last lap, and lap 0 when the first landmark was not logged.
  These laps are excluded from the per-type and standard/probe results. Verified on 6LM085: with -1 set
  to 0 and give_state_id, binary_licks + lap_type reproduce plot_licks_per_trialtype exactly.
- Lap k is release k*n_landmarks to (k+1)*n_landmarks-1, the same lap division as the reshapes in
  parse_bonsai_functions and Learning_curve_SW.ipynb.

Non-probe sessions (ses_settings['trial'] a dict) work too: one trial type, every complete lap is type 0,
and summarise_probe_session gives the same state_id as give_state_id.
"""
import numpy as np

import parse_bonsai_functions as pbf

# Stored in every summary as 'summary_version'. Increase it whenever summarise_probe_session's output changes:
# Learning_curve_SW_probe.ipynb then recomputes cached sessions with an older version instead of reusing them.
# Summaries saved before this key existed count as version 1.
SUMMARY_VERSION = 1


def get_trial_types(ses_settings):
    """Landmark-identity sequence and probability of every trial type.

    Returns (seqs, probs): seqs (n_types, n_landmarks) int array of lm_ids in corridor order, probs (n_types,).
    A session whose 'trial' is a single dict gives one trial type with probability 1."""
    rew_odour, _, non_rew_odour, _ = pbf.parse_rew_lms(ses_settings)
    trials = ses_settings['trial']
    if not isinstance(trials, list):
        trials = [{'probability': 1.0, 'trial': trials}]

    seqs, probs = [], []
    for t in trials:
        ids = []
        for lm in t['trial']['landmarks']:
            odour = lm[0]['odour']
            if odour in rew_odour:
                ids.append(int(np.where(rew_odour == odour)[0][0]))
            elif odour in non_rew_odour:
                ids.append(int(np.where(non_rew_odour == odour)[0][0]) + len(rew_odour))
            else:
                raise ValueError(f"Landmark odour {odour} is neither a goal nor a distractor odour")
        seqs.append(ids)
        probs.append(float(t.get('probability', np.nan)))
    seqs, probs = np.array(seqs, dtype=int), np.array(probs)
    if len(probs) > 1 and np.nanargmax(probs) != 0:
        print(f"WARNING: trial type 0 (p={probs[0]}) is not the most frequent one (p={probs}); "
              "it is still treated as the standard corridor, as in parse_bonsai_functions.")
    return seqs, probs


def landmark_labels(ses_settings):
    """Plot label for every lm_id: goals 'A', 'B', ... and distractors 'd1', 'd2', ..., each with its texture.

    Index with trial_type_seqs[t] to label the corridor positions of trial type t."""
    rew_odour, _, non_rew_odour, _ = pbf.parse_rew_lms(ses_settings)
    trials = ses_settings['trial']
    first = trials[0]['trial'] if isinstance(trials, list) else trials
    texture = {lm[0]['odour']: lm[0]['texture'] for lm in first['landmarks']}
    labels = [f"{chr(ord('A') + i)}\n{texture.get(o, '')}" for i, o in enumerate(rew_odour)]
    labels += [f"d{i + 1}\n{texture.get(o, '')}" for i, o in enumerate(non_rew_odour)]
    return np.array(labels)


def group_trial_types(seq_dict):
    """Group trial types across sessions by their landmark order, so the same probe gets the same id everywhere.

    Trial type indices are per session: index 1 is the B/d1 swap in 6LM085-6LM099 but the C/d3 swap from
    6LM100 on (where B/d1 became index 3). Grouping by order makes one probe one group in every session.

    Returns (groups, type_to_group):
      groups         list of dicts {'order': tuple of landmark_labels in corridor order, 'standard': bool,
                     'name': e.g. 'standard' or 'probe 1: B<->d1', 'sessions': [dates]}. Standard
                     corridor(s) come first, then probes in order of first appearance.
      type_to_group  {date: int array, trial type index -> group index}. Map a session's lap_type with
                     np.where(lap_type >= 0, type_to_group[date][lap_type], -1).
    """
    found = {}  # order -> (first date, trial index, standard?, short names of the swapped landmarks)
    for d in sorted(seq_dict):
        sm = seq_dict[d]
        lab = landmark_labels(sm['settings'])
        short = np.array([l.split('\n')[0] for l in lab])
        seqs = sm['trial_type_seqs']
        for t, ids in enumerate(seqs):
            order = tuple(lab[ids])
            if order in found:
                found[order]['sessions'].append(d)
                continue
            diff = np.where(ids != seqs[0])[0]
            swapped = '<->'.join(short[seqs[0][diff]]) if 0 < len(diff) <= 3 else ' '.join(short[ids])
            found[order] = {'order': order, 'standard': t == 0, 'first': (d, t), 'swap': swapped, 'sessions': [d]}

    groups = sorted(found.values(), key=lambda g: (not g['standard'], g['first']))
    n_std = sum(g['standard'] for g in groups)
    if n_std > 1:
        print(f"WARNING: {n_std} different standard corridors (trial type 0) in these sessions")
    k = 0
    for g in groups:
        if g['standard']:
            g['name'] = 'standard' if n_std == 1 else f"standard: {' '.join(x.split(chr(10))[0] for x in g['order'])}"
        else:
            k += 1
            g['name'] = f"probe {k}: {g['swap']}"
        del g['first'], g['swap']
    index = {g['order']: i for i, g in enumerate(groups)}

    type_to_group = {}
    for d, sm in seq_dict.items():
        lab = landmark_labels(sm['settings'])
        type_to_group[d] = np.array([index[tuple(lab[ids])] for ids in sm['trial_type_seqs']], dtype=int)
    return groups, type_to_group


def add_lap_groups(seq_dict):
    """Write the cross-session grouping of group_trial_types into every session summary (in place).

    Adds to each summary:
      lap_group         (n_laps,) group index of every lap, -1 = unmatched lap
      lap_group_name    (n_laps,) group name of every lap, e.g. 'standard', 'probe 1: B<->d1', 'unmatched'
      trial_type_group  (n_trial_types,) group index of each of this session's trial types
      probe_groups      the full group list (same in every session): name, order, standard, sessions
    Group indices are only valid within one seq_dict / npz file, because they depend on which sessions are
    grouped together. Learning_curve_SW_probe.ipynb therefore regroups the whole file on every save.
    Returns (groups, changed): changed is True if any session's grouping was new or different."""
    groups, type_to_group = group_trial_types(seq_dict)
    names = np.array([g['name'] for g in groups] + ['unmatched'], dtype=object)  # index -1 -> 'unmatched'
    changed = False
    for d, sm in seq_dict.items():
        lt = sm['lap_type']
        lap_group = np.where(lt >= 0, type_to_group[d][np.maximum(lt, 0)], -1)
        old = sm.get('lap_group')
        if (old is None or not np.array_equal(old, lap_group)
                or [g['name'] for g in sm.get('probe_groups', [])] != [g['name'] for g in groups]
                or [g['sessions'] for g in sm.get('probe_groups', [])] != [g['sessions'] for g in groups]):
            changed = True
        sm['lap_group'] = lap_group
        sm['lap_group_name'] = names[lap_group].astype(str)
        sm['trial_type_group'] = type_to_group[d]
        sm['probe_groups'] = groups
    return groups, changed


def saved_groups(seq_dict):
    """The probe_groups saved in seq_dict (by add_lap_groups when the npz was written).

    If a summary lacks them or the sessions disagree (summaries that were never saved through the
    notebook), regroups seq_dict in place instead, with a message."""
    lists = [sm.get('probe_groups') for sm in seq_dict.values()]
    if any(l is None for l in lists) or any([g['name'] for g in l] != [g['name'] for g in lists[0]] for l in lists):
        print("No consistent saved lap groups in these summaries: grouping these sessions now")
        return add_lap_groups(seq_dict)[0]
    return lists[0]


def group_colours(groups):
    """One colour per group from group_trial_types: light grey for the standard corridor, probes from
    NineteenEightyNine (first 3), then Showgirl2 green and Midnight1 navy. NineteenEightyNine's 4th colour
    is almost the same blue as its 2nd, so it is not used. Cycles (with a warning) after 5 probes."""
    import era_brewer
    grey = era_brewer.ERA_PALETTES['TorturedPoet']['colors'][1]
    palette = (era_brewer.era_brew('NineteenEightyNine', n=3, brew_type='discrete')
               + [era_brewer.ERA_PALETTES['Showgirl2']['colors'][6],     # green
                  era_brewer.ERA_PALETTES['Midnight1']['colors'][2]])    # dark navy
    n_probe = sum(not g['standard'] for g in groups)
    if n_probe > len(palette):
        print(f"WARNING: {n_probe} probe orders but only {len(palette)} probe colours; colours repeat")
    cols, k = [], 0
    for g in groups:
        if g['standard']:
            cols.append(grey)
        else:
            cols.append(palette[k % len(palette)])
            k += 1
    return cols


def reshape_laps(values, n_landmarks, fill=0):
    """(n_releases,) -> (n_laps, n_landmarks), padding the incomplete last lap with `fill`."""
    values = np.asarray(values, dtype=float)
    n_laps = int(np.ceil(len(values) / n_landmarks))
    out = np.full(n_laps * n_landmarks, fill, dtype=float)
    out[:len(values)] = values
    return out.reshape(n_laps, n_landmarks)


def classify_laps(lm_id_laps, trial_type_seqs):
    """Trial type of every lap (row of lm_id_laps), -1 if it matches none."""
    lap_type = np.full(lm_id_laps.shape[0], -1, dtype=int)
    for i, lap in enumerate(lm_id_laps):
        match = np.where((trial_type_seqs == lap).all(axis=1))[0]
        if len(match):
            lap_type[i] = match[0]
    return lap_type


def to_canonical(laps_matrix, lm_id_laps, canon_pos):
    """Reorder each lap's columns from corridor position to canonical position (see module docstring).

    Laps that are not a permutation of all landmarks (the padded last lap) keep NaN in the missing columns."""
    out = np.full(laps_matrix.shape, np.nan)
    for i in range(laps_matrix.shape[0]):
        ids = lm_id_laps[i]
        if np.any(np.isnan(ids)):
            continue
        ids = ids.astype(int)
        valid = ids >= 0
        out[i, canon_pos[ids[valid]]] = laps_matrix[i, valid]
    return out


def give_state_id_canonical(rewarded_canonical, goals, laps_needed):
    """give_state_id from parse_bonsai_functions, applied to rewards in canonical columns.

    Same state machine (state advances when the defining goal was rewarded in the lap), but the goal is
    looked up by identity, so a moved goal on a probe lap is read correctly. NaN (missing) counts as not
    rewarded."""
    rew = np.nan_to_num(rewarded_canonical, nan=0)
    state_id = np.zeros(len(rew), dtype=int)

    if laps_needed == 2:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 2:
            g1, g2 = goals[flips[0]], goals[flips[1]]
        else:
            g1 = goals[flips[0]]
            g2 = goals[-1] if goals[-1] - goals[0] > 0 else goals[2]
        for i in range(len(rew) - 1):
            if rew[i, g1] == 1:
                state_id[i + 1] = 1
            if state_id[i] == 1 and rew[i, g2] == 1:
                state_id[i + 1] = 0
            elif state_id[i] == 1 and rew[i, g2] == 0:
                state_id[i + 1] = state_id[i]

    elif laps_needed == 3:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 3:
            g1, g2, g3 = goals[flips[0]], goals[flips[1]], goals[flips[2]]
        else:
            g1, g2 = goals[flips[0]], goals[flips[1]]
            g3 = goals[-1] if goals[-1] - goals[0] > 0 else goals[2]
        for i in range(len(rew) - 1):
            if rew[i, g1] == 1:
                state_id[i + 1] = 1
            if state_id[i] == 1 and rew[i, g2] == 1:
                state_id[i + 1] = 2
            elif state_id[i] == 1 and rew[i, g2] == 0:
                state_id[i + 1] = state_id[i]
            elif state_id[i] == 2 and rew[i, g3] == 1:
                state_id[i + 1] = 0
            elif state_id[i] == 2 and rew[i, g3] == 0:
                state_id[i + 1] = state_id[i]

    return state_id


def calc_stable_conditional_matrix_probe(licked_all, rewarded_all, release_canon, goals, n_landmarks,
                                         release_lap_type=None, lap_types=None):
    """calc_stable_conditional_matrix with the true landmark at every release instead of the tiled standard order.

    release_canon: canonical position of every released landmark (n_releases,). For a session without probe
    laps it equals the tiled order and the result is identical to calc_stable_conditional_matrix.
    lap_types: if given, only transitions *from* a goal reward on a lap of these types are counted
    (e.g. [0] = standard laps, the probe types = probe laps). The next lick / next goal may lie on the
    following lap, whatever its type."""
    n_goals = len(np.unique(goals))
    transition_prob = np.zeros((n_goals, n_landmarks))
    control_prob = np.zeros((n_goals, n_landmarks))
    ideal_prob = np.zeros((n_goals, n_landmarks))

    licked_lm_ix = np.where(licked_all == 1)[0]
    controlled_lm_ix = np.where(np.isin(release_canon, goals))[0]

    for g in range(n_goals):
        rewards = np.intersect1d(np.where(rewarded_all == 1)[0], np.where(release_canon == goals[g])[0])
        rewards = rewards[:-1]  # the original never counts each goal's last reward; kept so the numbers match
        if lap_types is not None:
            rewards = rewards[np.isin(release_lap_type[rewards], lap_types)]
        for reward in rewards:
            next_lick = licked_lm_ix[licked_lm_ix > reward]
            next_control = controlled_lm_ix[controlled_lm_ix > reward]
            if len(next_lick) == 0 or len(next_control) == 0:
                continue  # end of session (the original skips the last reward for the same reason)
            transition_prob[g, int(release_canon[next_lick[0]])] += 1
            control_prob[g, int(release_canon[next_control[0]])] += 1

    for g in range(n_goals):
        next_goal = goals[g + 1] if g + 1 < len(goals) else goals[0]
        ideal_prob[g, next_goal] += 1

    return transition_prob, control_prob, ideal_prob


def seq_fraction_from_matrix(test_prob, goals):
    """calc_stable_seq_fraction's performance from a conditional matrix: (overall, [per goal])."""
    perf = []
    for i in range(len(goals)):
        next_goal = goals[(i + 1) % len(goals)]
        perf.append(float(pbf.safe_divide(test_prob[i, next_goal], np.sum(test_prob[i, :]))))
    return float(np.nanmean(perf)) if len(perf) else np.nan, perf


def state_lick_hists(licks_laps, state_id, laps_needed, lap_mask=None):
    """Fraction of laps with a lick at each column, per lap state: {'Lap1': hist, 'Lap2': ..., 'n_Lap1': n_laps}."""
    out = {}
    mask = np.ones(len(state_id), bool) if lap_mask is None else lap_mask
    for s in range(laps_needed):
        laps = licks_laps[mask & (state_id == s)]
        out[f'Lap{s + 1}'] = np.nanmean(laps, axis=0) if len(laps) else np.full(licks_laps.shape[1], np.nan)
        out[f'n_Lap{s + 1}'] = int(len(laps))
    return out


def polar_format(hists, laps_needed):
    """plot_polar_licks_per_state's state_output format: each hist closed (first point appended) and
    interpolated to 100 points."""
    out = {}
    for s in range(laps_needed):
        h = np.append(hists[f'Lap{s + 1}'], hists[f'Lap{s + 1}'][0])
        out[f'Lap{s + 1}'] = np.interp(np.linspace(0, len(h) - 1, 100), np.arange(len(h)), h)
    return out


def summarise_probe_session(sess_dataframe, ses_settings, verbose=True):
    """Session summary for the probe npz (see Learning_curve_SW_probe.ipynb).

    The first keys repeat Learning_curve_SW.ipynb's session_summary (positional binary_licks / rewarded_all,
    lick_rate, laps_needed). Two of them are computed differently:
      state_id      identity-based (give_state_id_canonical), so probe laps are labelled correctly. For a
                    session without probe laps it equals give_state_id.
      state_output  polar lick histograms from *standard laps only* (lap_type 0), so they stay comparable
                    with the regular summaries. The incomplete last lap (type -1) is left out as well, which
                    is the only difference from plot_polar_licks_per_state on a session without probes
                    (< 0.01 on 6LM084).
    performance['all'] equals calc_stable_seq_fraction exactly on a session without probes (checked on 6LM084).
    Probe-specific keys:
      is_probe_session, trial_type_seqs (n_types, n_lm) lm_ids per position, trial_type_probs,
      lap_type (n_laps,) 0 standard / >0 probe / -1 unmatched,
      lm_id (n_laps, n_lm) identity at each position (NaN = padding),
      binary_licks_canonical, rewarded_all_canonical (n_laps, n_lm) in canonical columns,
      canonical_lm_id (n_lm,) identity at each canonical position (= trial_type_seqs[0]),
      state_hists_per_type {type: {'Lap1': hist over canonical positions, 'n_Lap1': n_laps, ...}},
      performance {'all'|'standard'|'probe': {'transition': x, 'control': x, 'transition_per_goal': [...],
                   'control_per_goal': [...], 'transition_matrix', 'control_matrix'}},
      hit_rate, fa_rate, d_prime.
    """
    n_lm = ses_settings.get('n_landmarks', 10)
    goals, _ = pbf.parse_stable_goal_ids(ses_settings)
    laps_needed = pbf.calc_laps_needed(ses_settings)
    seqs, probs = get_trial_types(ses_settings)
    canon_pos = np.empty(n_lm, dtype=int)
    canon_pos[seqs[0]] = np.arange(n_lm)  # canon_pos[lm_id] = position of that landmark in trial type 0

    hit_rate, fa_rate, d_prime, _, _, licked_all, rewarded_all = pbf.calc_hit_fa(sess_dataframe, ses_settings)
    _, _, _, _, _, lm_id = pbf.find_targets_distractors(sess_dataframe, ses_settings)

    licks_laps = reshape_laps(licked_all, n_lm)
    rew_laps = reshape_laps(rewarded_all, n_lm)
    lm_id_laps = reshape_laps(lm_id, n_lm, fill=np.nan)
    lap_type = classify_laps(lm_id_laps, seqs)

    licks_canon = to_canonical(licks_laps, lm_id_laps, canon_pos)
    rew_canon = to_canonical(rew_laps, lm_id_laps, canon_pos)
    state_id = give_state_id_canonical(rew_canon, goals, laps_needed)

    # canonical position of every release and the type of the lap it is on
    release_canon = canon_pos[lm_id.astype(int)]
    release_lap_type = np.repeat(lap_type, n_lm)[:len(lm_id)]

    performance = {}
    probe_types = list(range(1, len(seqs)))
    for name, types in [('all', None), ('standard', [0]), ('probe', probe_types)]:
        if name == 'probe' and not probe_types:
            continue
        tm, cm, _ = calc_stable_conditional_matrix_probe(licked_all, rewarded_all, release_canon, goals, n_lm,
                                                         release_lap_type, types)
        perf, perf_goal = seq_fraction_from_matrix(tm, goals)
        ctrl, ctrl_goal = seq_fraction_from_matrix(cm, goals)
        performance[name] = {'transition': perf, 'control': ctrl, 'transition_per_goal': perf_goal,
                             'control_per_goal': ctrl_goal, 'transition_matrix': tm, 'control_matrix': cm,
                             'n_transitions': int(tm.sum())}  # few transitions (e.g. 6LM103 probe: 2) -> noisy

    state_output, state_hists_per_type = None, {}
    if laps_needed > 1:
        state_output = polar_format(state_lick_hists(licks_canon, state_id, laps_needed, lap_type == 0),
                                    laps_needed)
        for t in range(len(seqs)):
            state_hists_per_type[t] = state_lick_hists(licks_canon, state_id, laps_needed, lap_type == t)

    if verbose:
        types, counts = np.unique(lap_type, return_counts=True)
        print(f"  {len(lap_type)} laps; lap types " + ", ".join(f"{t}: {c}" for t, c in zip(types, counts))
              + f"; performance all {performance['all']['transition']:.2f} (ctrl {performance['all']['control']:.2f})"
              + "".join(f", {k} {v['transition']:.2f} (n={v['n_transitions']})" for k, v in performance.items() if k != 'all'))
        if lap_type[0] == -1:
            # first landmark not logged: estimate_lm_events inserts a placeholder (odour 0) at position 0, so
            # lap 0 matches no trial type. The lap division is unaffected (e.g. 6LM086, 6LM091, 6LM092, 6LM094).
            print("  note: lap 0 set to -1 (first landmark not logged, placeholder inserted by estimate_lm_events)")
        if (lap_type[1:-1] == -1).any():
            print(f"  WARNING: {(lap_type[1:-1] == -1).sum()} complete laps after lap 0 match no trial type "
                  "(release missing or lap division shifted) - check this session")

    return {
        'settings': ses_settings,
        'goals': goals,
        'binary_licks': licks_laps,
        'rewarded_all': rew_laps,
        'lick_rate': pbf.calc_lick_rate_per_lap(sess_dataframe, ses_settings),
        'state_id': state_id,
        'laps_needed': laps_needed,
        'state_output': state_output,
        'is_probe_session': len(seqs) > 1,
        'trial_type_seqs': seqs,
        'trial_type_probs': probs,
        'lap_type': lap_type,
        'lm_id': lm_id_laps,
        'canonical_lm_id': seqs[0],
        'binary_licks_canonical': licks_canon,
        'rewarded_all_canonical': rew_canon,
        'state_hists_per_type': state_hists_per_type,
        'performance': performance,
        'hit_rate': hit_rate,
        'fa_rate': fa_rate,
        'd_prime': d_prime,
        'summary_version': SUMMARY_VERSION,
    }

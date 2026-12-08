from aeon.io.reader import Csv, Reader
import aeon.io.api as aeon
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
import datetime
import json
import re
import os

class AnalogData(Reader):
    def __init__(self, pattern, columns, channels, extension="bin"):
        super().__init__(pattern, columns, extension)
        self.channels = channels

    def read(self, file):
        data = np.fromfile(file, dtype=np.float64)
        data = np.reshape(data, (-1, self.channels))
        return pd.DataFrame(data, columns=self.columns)
    
def get_trial_settings(ses_settings):
    """Handle both old (dict) and new (list of dicts) trial settings format."""
    trial = ses_settings['trial']
    if isinstance(trial, list):
        return trial[0]['trial']
    return trial

def match_session_folder(mouse_path, key):
    """The session folder in mouse_path whose name contains `key` (a date, session tag or id), or None.

    A plain substring match is ambiguous for short tags: 't1' is also in '...-t10' and '...-t11'.
    Folders where `key` stands as a whole token (not preceded or followed by a letter or digit, e.g.
    '-t1' at the end of the name or 'full030_') therefore win. Only when there is none does it fall
    back to the substring match (so a date such as '20261007' still finds '..._date-20261007T145727').
    If several folders still match (cohort3's funcimg tree has one folder per suite2p rerun of the same
    recording), it keeps the old behaviour of returning the last one listed, but prints a warning."""
    folders = [f for f in Path(mouse_path).iterdir() if f.is_dir() and key in f.name]
    token = re.compile(rf'(?<![0-9A-Za-z]){re.escape(key)}(?![0-9A-Za-z])')
    exact = [f for f in folders if token.search(f.name)]
    matches = exact or folders
    if len(matches) > 1:
        print(f"WARNING: '{key}' matches several session folders in {mouse_path}: "
              + ', '.join(sorted(f.name for f in matches)) + f"; using {matches[-1].name}")
    return matches[-1] if matches else None


def find_base_path(mouse,date,root):
    return match_session_folder(Path(root) / f"sub-{mouse}", date)

def get_available_session_dates(root, mouse_id, start_date=None, end_date=None):
    """
    # Call ALL sessions for a mouse - only useful where folders exclude pretraining sessions
    dates = get_available_session_dates(root, "003")

    # Call sessions from a specific date onwards
    dates = get_available_session_dates(root, "003", start_date="20260120")

    # Call sessions up to a specific date
    dates = get_available_session_dates(root, "003", end_date="20260122")

    # Call sessions in a specific range 
    dates = get_available_session_dates(root, "003", "20260120", "20260122")

    """
    from datetime import datetime, timedelta
    
    mouse_path = Path(root) / f"sub-{mouse_id}"
    
    if not mouse_path.exists():
        print(f"Warning: Mouse path {mouse_path} does not exist")
        return []
    
    available_dates = []
    
    if start_date is None and end_date is None:
        print(f"Finding all sessions for mouse {mouse_id}...")
        
        for folder in mouse_path.iterdir():
            if folder.is_dir():
                date_match = re.search(r'(\d{8})', folder.name)
                if date_match:
                    date_str = date_match.group(1)
                    available_dates.append(date_str)
                    print(f"Found session: {date_str}")
        
        available_dates.sort()
    
    else:
        print(f"Finding sessions for mouse {mouse_id}...")
        all_session_dates = []
        
        for folder in mouse_path.iterdir():
            if folder.is_dir():
                date_match = re.search(r'(\d{8})', folder.name)
                if date_match:
                    all_session_dates.append(date_match.group(1))
        
        all_session_dates.sort()
        
        for date_str in all_session_dates:
            include = True
            
            if start_date is not None:
                if date_str < start_date:
                    include = False
            
            if end_date is not None:
                if date_str > end_date:
                    include = False
            
            if include:
                available_dates.append(date_str)
                print(f"Found session: {date_str}")
    
    print(f"\nTotal sessions found: {len(available_dates)}")
    return available_dates



def load_settings(base_path):
    settings_path = Path(base_path) / "behav/session-settings/"
    json_files = list(settings_path.glob("*.json")) or False
    if json_files:
        settings_file = json_files[0]
    else:
        try:
            settings_file = list(settings_path.glob("*.csv"))[0]
        except:
            raise FileNotFoundError(f"No valid JSON found in {settings_path}")
    with open(settings_file, 'r') as file:
        settings = json.load(file)
    ses_settings = settings["value"]

    rig_path = Path(base_path) / "behav/rig-settings/"
    rig_file = list(rig_path.glob("*.json"))[0]
    with open(rig_file, 'r') as file:
        rig_settings = json.load(file)
    rig_settings = rig_settings["value"]
    
    # detect n_landmarks
    if 'n_landmarks' not in ses_settings:
        if 'trial' in ses_settings:
            trial = get_trial_settings(ses_settings)
            if 'landmarks' in trial:
                ses_settings['n_landmarks'] = len(trial['landmarks'])
            else:
                # fallback to 10 LMs
                ses_settings['n_landmarks'] = 10
        else:
            # fallback to 10 LMs
            ses_settings['n_landmarks'] = 10
    
    return ses_settings, rig_settings


class FrozenClockError(RuntimeError):
    """The behaviour streams share (almost) a single timestamp because the analog/DAQ clock stopped."""


QC_STREAMS = ["experiment-events", "licks", "treadmill-speed", "current-position", "reward", "current-landmark"]

# current-landmark CSV layouts. Bonsai only ever appended columns, so every version is a prefix of LM_COLUMNS:
#   8 cols  ... Visited                         (cohort3, ~Jan 2026, e.g. sub-001 6LM053-6LM070)
#   9 cols  ... Visited, RewardDelivered        (cohort3, Feb-Apr 2026, incl. the probe sessions 6LM085-6LM116)
#   11 cols ... RewardDelivered, IsGap, IgnoreInBoundaryCalculations (GoalProgress and later)
# A still older layout put Count last (LM_COLUMNS_COUNT_LAST); it is detected by 'Odour' not being a string.
LM_COLUMNS = ["Seconds", "Count", "Size", "Texture", "Odour", "SequencePosition", "Position",
              "Visited", "RewDel", "IsGap", "Boundary"]
LM_COLUMNS_COUNT_LAST = ["Seconds", "Size", "Texture", "Odour", "SequencePosition", "Position", "Visited", "Count"]


def landmark_columns(base_path):
    """Column names for the current-landmark CSV of a session, chosen from the number of columns in its header.

    The header itself is not usable as names (texture and odour are both called 'Value.Value.Landmark')."""
    f = sorted((Path(base_path) / "behav/current-landmark").glob("*.csv"))
    if not f:
        return LM_COLUMNS
    n_cols = len(pd.read_csv(f[0], nrows=0).columns)
    if n_cols > len(LM_COLUMNS):
        raise ValueError(f"{f[0]}: {n_cols} landmark columns, but only {len(LM_COLUMNS)} are known ({LM_COLUMNS}). "
                         "Bonsai probably logs a new field: add its name to LM_COLUMNS.")
    return LM_COLUMNS[:n_cols]


def check_stream_integrity(base_path, min_unique_frac=0.05, max_analog_gap_s=5.0, min_analog_s=60.0):
    """Read-only check of the Bonsai CSV streams of one session, run by load_data before it builds the dataframe.

    Bonsai stamps every stream (events, licks, position, landmarks, rewards, cameras) with the time of
    the latest NIDAQ analog buffer. If the analog acquisition stops, the analog-data files stay short and
    every later row of every stream inherits the last buffer time. load_data then drops the duplicate
    timestamps and silently keeps ~1 row per stream. Example: sub-006 ses-seq8-001 (GoalProgress,
    2026-11-24) logged 46 buffers (1.02 s) while behaviour ran for ~41 min; 2772 events, 136 rewards
    and 930 landmark rows all carry t = 1.0228 s.

    Reference values from healthy sessions: every stream has >= 70% distinct timestamps (100% for
    events, licks, rewards and landmarks) and ends within a second of the analog stream.

    Returns a dict with
        analog_ok      False if analog-data is missing, ends > max_analog_gap_s before the behaviour
                       streams, or is shorter than min_analog_s (no barcode/photodiode -> no imaging alignment)
        clock_frozen   True if any stream with > 50 rows has fewer than min_unique_frac distinct timestamps
        analog_n_buffers, analog_end_s, streams {name: {rows, unique_frac, end_s}}, warnings [str]
    """
    behav = Path(base_path) / "behav"
    qc = {'analog_ok': True, 'clock_frozen': False, 'analog_n_buffers': 0, 'analog_end_s': None,
          'streams': {}, 'warnings': []}

    a_csv = sorted((behav / "analog-data").glob("*.csv"))
    a_bin = sorted((behav / "analog-data").glob("*.bin"))
    if not a_csv or not a_bin:
        qc['analog_ok'] = False
        qc['warnings'].append("analog-data .csv and/or .bin missing")
    else:
        a = pd.read_csv(a_csv[0], usecols=[0]).iloc[:, 0]
        qc['analog_n_buffers'] = len(a)
        qc['analog_end_s'] = float(a.max()) if len(a) else 0.0

    for s in QC_STREAMS:
        f = sorted((behav / s).glob("*.csv"))
        if not f:
            qc['warnings'].append(f"{s}: missing")
            continue
        t = pd.read_csv(f[0], usecols=[0]).iloc[:, 0]
        info = {'rows': len(t), 'unique_frac': t.nunique() / max(len(t), 1),
                'end_s': float(t.max()) if len(t) else 0.0}
        qc['streams'][s] = info
        if len(t) > 50 and info['unique_frac'] < min_unique_frac:
            qc['clock_frozen'] = True
            qc['warnings'].append(f"{s}: {len(t)} rows but only {t.nunique()} distinct timestamps")

    stream_end = max((v['end_s'] for v in qc['streams'].values()), default=0.0)
    if qc['analog_end_s'] is not None:
        if stream_end > qc['analog_end_s'] + max_analog_gap_s:
            qc['analog_ok'] = False
            qc['warnings'].append(f"analog-data ends at {qc['analog_end_s']:.1f} s, behaviour streams at {stream_end:.1f} s")
        if qc['analog_end_s'] < min_analog_s:
            qc['analog_ok'] = False
            qc['warnings'].append(f"analog-data only {qc['analog_end_s']:.1f} s long ({qc['analog_n_buffers']} buffers)")
    if qc['clock_frozen']:
        qc['warnings'].append("timestamps frozen: the DAQ clock stopped, time-based metrics are invalid")
    return qc


def load_data(base_path, strict=True):
    """Load the Bonsai behaviour streams of one session into a single time-indexed dataframe.

    Runs check_stream_integrity first and prints every problem as a DATA QUALITY WARNING. The QC dict
    is attached as sess_dataframe.attrs['data_quality'].
    - Missing/truncated analog data with a working clock: loads as before, 'Buffer' is NaN where absent.
    - Frozen clock (DAQ stopped, all streams share one timestamp): raises FrozenClockError when
      strict=True (default), because duplicate-timestamp removal would silently discard almost all rows.
      Use parse_bonsai_recovery.load_data_frozen_clock to rebuild timing from row order instead, or
      strict=False to get the (collapsed) dataframe anyway.
    """
    qc = check_stream_integrity(base_path)
    for w in qc['warnings']:
        print(f"DATA QUALITY WARNING [{Path(base_path).name}]: {w}")
    if qc['clock_frozen'] and strict:
        raise FrozenClockError(
            f"{Path(base_path).name}: behaviour timestamps are frozen (analog/DAQ clock stopped at "
            f"{qc['analog_end_s'] or float('nan'):.2f} s after {qc['analog_n_buffers']} buffers). "
            "Time-based metrics cannot be computed from the timestamps. Use "
            "parse_bonsai_recovery.load_data_frozen_clock(base_path, ses_settings) to reconstruct timing "
            "from row order, or load_data(..., strict=False) to load the collapsed data anyway.")

    events_reader = Csv("behav/experiment-events/*", ["Seconds", "Value"])
    events_data = aeon.load(Path(base_path), events_reader)

    lick_reader = Csv("behav/licks/*", ["Seconds", "Value"])
    lick_data = aeon.load(Path(base_path), lick_reader)

    rewards_reader = Csv("behav/reward/*", ["Seconds", "Value"])
    rewards_data = aeon.load(Path(base_path), rewards_reader)

    position_reader = Csv("behav/current-position/*", ["Seconds","Value.X","Value.Y","Value.Z","Value.Length", "Value.LengthFast", "Value.LengthSquared"])
    position_data = aeon.load(Path(base_path), position_reader)

    treadmill_reader = Csv("behav/treadmill-speed/*", ["Seconds", "Value"])
    treadmill_data = aeon.load(Path(base_path), treadmill_reader)

    if list((Path(base_path) / "behav/analog-data").glob("*.csv")):
        buffer_reader = Csv("behav/analog-data/*", ["Seconds", "Value"])
        buffer_data = aeon.load(Path(base_path), buffer_reader)
    else:  # no analog CSV: empty Buffer column, the crop below is then skipped
        buffer_data = pd.DataFrame({'Value': pd.Series(dtype=float)}, index=events_data.index[:0])

    if os.path.exists(Path(base_path) / "behav/current-landmark/"):
        # the number of columns depends on the Bonsai version (see LM_COLUMNS)
        lm_reader = Csv("behav/current-landmark/*", landmark_columns(base_path))
        lm_data = aeon.load(Path(base_path), lm_reader)
        #if datatype of 'Odour' is not string, reload the file
        if lm_data['Odour'].dtype != object:
            lm_reader = Csv("behav/current-landmark/*", LM_COLUMNS_COUNT_LAST)
            lm_data = aeon.load(Path(base_path), lm_reader)
        lm_data = lm_data[lm_data['Visited'] == False]
        sess_lm_data = lm_data.drop_duplicates(subset=['Position'], keep='first')
        sess_lm_data = sess_lm_data[~sess_lm_data.index.duplicated(keep='first')]

    sess_events_data = events_data[~events_data.index.duplicated(keep='first')]
    sess_lick_data = lick_data[~lick_data.index.duplicated(keep='first')]
    sess_treadmill_data = treadmill_data[~treadmill_data.index.duplicated(keep='first')]
    sess_position_data = position_data[~position_data.index.duplicated(keep='first')]
    sess_reward_data = rewards_data[~rewards_data.index.duplicated(keep='first')]
    sess_reward_data = sess_reward_data[sess_reward_data['Value'] != 'ManualReward']  # exclude experimenter-triggered rewards
    sess_buffer_data = buffer_data[~buffer_data.index.duplicated(keep='first')]

    # events, rewards and landmarks are 100% distinct in healthy sessions; losing rows here means
    # rows with identical timestamps were discarded (position/treadmill normally lose ~30%, not checked)
    dedup_checks = [('events', events_data, sess_events_data), ('rewards', rewards_data, rewards_data[~rewards_data.index.duplicated(keep='first')])]
    if os.path.exists(Path(base_path) / "behav/current-landmark/"):
        dedup_checks.append(('landmarks', lm_data, lm_data[~lm_data.index.duplicated(keep='first')]))
    qc['dedup_lost'] = {}
    for name, raw, kept in dedup_checks:
        lost = len(raw) - len(kept)
        qc['dedup_lost'][name] = lost
        if len(raw) and lost / len(raw) > 0.01:
            msg = f"{name}: {lost}/{len(raw)} rows dropped because of duplicate timestamps"
            qc['warnings'].append(msg)
            print(f"DATA QUALITY WARNING [{Path(base_path).name}]: {msg}")

    if os.path.exists(Path(base_path) / "behav/current-landmark/"):
        sess_data = {
            'Events': pd.Series(sess_events_data['Value'], index=sess_events_data.index),
            'Licks': pd.Series(sess_lick_data['Value'], index=sess_lick_data.index),
            'Treadmill': pd.Series(sess_treadmill_data['Value'], index=sess_treadmill_data.index),
            'Position': pd.Series(sess_position_data['Value.Length'], index=sess_position_data.index),
            'Rewards': pd.Series(sess_reward_data['Value'], index=sess_reward_data.index),
            'Buffer': pd.Series(sess_buffer_data['Value'], index=sess_buffer_data.index),
            'LM_Count': pd.Series(sess_lm_data['Count'], index=sess_lm_data.index),
            'LM_Texture': pd.Series(sess_lm_data['Texture'], index=sess_lm_data.index),
            'LM_Odour': pd.Series(sess_lm_data['Odour'], index=sess_lm_data.index),
            'LM_Position': pd.Series(sess_lm_data['Position'], index=sess_lm_data.index)
        }
        #combine indices
        all_ix = sess_events_data.index.union(sess_lick_data.index).union(sess_treadmill_data.index).union(sess_position_data.index).union(sess_reward_data.index).union(sess_buffer_data.index).union(sess_lm_data.index)
        #take only unique indices
        all_ix = all_ix.unique()
    else:
        sess_data = {
            'Events': pd.Series(sess_events_data['Value'], index=sess_events_data.index),
            'Licks': pd.Series(sess_lick_data['Value'], index=sess_lick_data.index),
            'Treadmill': pd.Series(sess_treadmill_data['Value'], index=sess_treadmill_data.index),
            'Position': pd.Series(sess_position_data['Value.Length'], index=sess_position_data.index),
            'Rewards': pd.Series(sess_reward_data['Value'], index=sess_reward_data.index),
            'Buffer': pd.Series(sess_buffer_data['Value'], index=sess_buffer_data.index)
        }
        #combine indices
        all_ix = sess_events_data.index.union(sess_lick_data.index).union(sess_treadmill_data.index).union(sess_position_data.index).union(sess_reward_data.index).union(sess_buffer_data.index)
        #take only unique indices
        all_ix = all_ix.unique()

    

    sess_dataframe = pd.DataFrame(sess_data, index=all_ix)
    # limit_direction='both' also fills rows before a stream's first sample (e.g. treadmill
    # samples logged before the first position sample), which plain interpolate() leaves NaN
    sess_dataframe['Position'] = sess_dataframe['Position'].interpolate(limit_direction='both')
    sess_dataframe['Treadmill'] = sess_dataframe['Treadmill'].interpolate(limit_direction='both')
    with pd.option_context("future.no_silent_downcasting", True):
        sess_dataframe['Licks'] = sess_dataframe['Licks'].fillna(False).astype(bool) 

    #crop sess_dataframe to when Buffer starts being non-zero if buffer data is available, otherwise keep all data
    if 'Buffer' in sess_dataframe.columns and not sess_dataframe['Buffer'].isna().all():
        sess_dataframe = sess_dataframe[sess_dataframe['Buffer'] >= 0]

    sess_dataframe.attrs['data_quality'] = qc
    return sess_dataframe

def get_event_parsed(sess_dataframe, ses_settings):

    lick_position = sess_dataframe['Position'].values[sess_dataframe['Licks'].values > 0]
    lick_times = sess_dataframe.index[sess_dataframe['Licks'].values > 0]
    reward_times = sess_dataframe.index[sess_dataframe['Rewards'].notna()]
    reward_positions = sess_dataframe['Position'].values[sess_dataframe['Rewards'].notna()]

    if 'LM_Count' in sess_dataframe.columns:
        release_df,sess_dataframe = estimate_lm_events(sess_dataframe, ses_settings)
    else:
        release_df = estimate_release_events(sess_dataframe, ses_settings)

    return lick_position, lick_times, reward_times, reward_positions, release_df

def parse_rew_lms(ses_settings):
    trial = get_trial_settings(ses_settings)

    rew_odour = []
    rew_texture = []
    non_rew_odour = []
    non_rew_texture = []
    index = []

    for i in trial['landmarks']:
        for j in i:
            if j['rewardSequencePosition'] > -1:
                if not np.isin(j['rewardSequencePosition'], index): # avoid double counting of odours
                    rew_odour.append(j['odour'])
                    rew_texture.append(j['texture'])
                    index.append(j['rewardSequencePosition'])
            else:
                non_rew_odour.append(j['odour'])
                non_rew_texture.append(j['texture'])

    rew_odour = np.array(rew_odour)[np.argsort(index)]
    rew_texture = np.array(rew_texture)[np.argsort(index)]
    non_rew_odour = np.unique(non_rew_odour)
    non_rew_texture = np.unique(non_rew_texture)
    non_rew_odour = non_rew_odour[non_rew_odour != 'odour0']
    non_rew_texture = non_rew_texture[non_rew_texture != 'grey']
    return rew_odour, rew_texture, non_rew_odour, non_rew_texture

def parse_stable_goal_ids(ses_settings):
    trial = get_trial_settings(ses_settings)

    num_lms = len(trial['landmarks'])
    num_goals = ses_settings['availableRewardPositions']
    lm_ids = np.arange(num_lms)
    goal_counter = 0
    goals = []
    while goal_counter < num_goals:
        for i in range(num_lms):
            for j in trial['landmarks'][i]:
                if j['rewardSequencePosition'] == goal_counter:
                    goals.append(i)
                    goal_counter += 1
                    if goal_counter >= num_goals:
                        break
    return goals, lm_ids

def plot_ethogram(sess_dataframe,ses_settings):
    lick_position = sess_dataframe['Position'].values[sess_dataframe['Licks'].values > 0]
    lick_times = sess_dataframe.index[sess_dataframe['Licks'].values > 0]
    reward_times = sess_dataframe.index[sess_dataframe['Rewards'].notna()]
    reward_positions = sess_dataframe['Position'].values[sess_dataframe['Rewards'].notna()]
    if 'LM_Count' in sess_dataframe.columns:
        release_df,sess_dataframe = estimate_lm_events(sess_dataframe, ses_settings)
    else:
        release_df = estimate_release_events(sess_dataframe, ses_settings)
    release_times = release_df.index.tolist() # time
    release_times = release_times[1:]  # remove first release for plotting because sometimes the timestamp is NaN
    release_positions = release_df["Position"].tolist()
    release_positions = release_positions[1:]  # remove first release for plotting because sometimes the timestamp is NaN   

    num_laps, sess_dataframe = divide_laps(sess_dataframe, ses_settings)

    plt.figure(figsize=(12, 6))
    plt.plot(sess_dataframe.index, sess_dataframe['Treadmill']/np.max(sess_dataframe['Treadmill']), label='Treadmill Speed', color='purple')
    plt.plot(sess_dataframe.index, sess_dataframe['Position']/np.max(sess_dataframe['Position']), label='Position', color='blue')
    plt.plot(lick_times, lick_position/np.max(sess_dataframe['Position']), marker='o', linestyle='', label='Licks', color='orange')
    plt.plot(release_times, release_positions/np.max(sess_dataframe['Position']), marker='o', linestyle='', label='Releases', color='red')
    plt.plot(reward_times, reward_positions/np.max(sess_dataframe['Position']), marker='o', linestyle='', label='Rewards', color='green')
    plt.plot(sess_dataframe.index, sess_dataframe['Buffer']/np.max(sess_dataframe['Buffer']), label='Analog Buffer', color='black')
    plt.plot(sess_dataframe.index, sess_dataframe['Lap']/num_laps, label='Laps', color='brown')

    plt.xlabel('Time (s)')
    plt.ylabel('Value')
    plt.title('Session Data Overview')
    plt.legend()
    plt.show()

def calc_hit_fa(sess_dataframe, ses_settings):
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']

    lick_position, lick_times, reward_times, reward_positions, release_df = get_event_parsed(sess_dataframe, ses_settings)

    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe, ses_settings)

    # Find release times for targets and distractors
    licked_target = np.zeros(len(target_positions))
    for idx, lm_pos in enumerate(target_positions):
        # Find when this target was released (release_df['Position'] contains LM_Position)
        release_time_idx = release_df.index[release_df['Position'] == lm_pos]
        if len(release_time_idx) > 0:
            release_time = release_time_idx[0]
            # Convert LM_Position to actual Position for lick checking
            try:
                if 'LM_Count' in sess_dataframe.columns:
                    true_ix = sess_dataframe.index[sess_dataframe['LM_Position'] == lm_pos][0]
                else:
                    true_ix = sess_dataframe.index[sess_dataframe['Position'] == lm_pos][0]
                true_pos = sess_dataframe['Position'].loc[true_ix]
                # Only licks after the release
                licks_after_release = lick_position[lick_times >= release_time]
                if np.any((licks_after_release > true_pos) & (licks_after_release < (true_pos + lm_size))):
                    licked_target[idx] = 1
            except IndexError:
                continue

    licked_distractor = np.zeros(len(distractor_positions))
    for idx, lm_pos in enumerate(distractor_positions):
        # Find when this distractor was released (release_df['Position'] contains LM_Position)
        release_time_idx = release_df.index[release_df['Position'] == lm_pos]
        if len(release_time_idx) > 0:
            release_time = release_time_idx[0]
            # Convert LM_Position to actual Position for lick checking
            try:
                if 'LM_Count' in sess_dataframe.columns:
                    true_ix = sess_dataframe.index[sess_dataframe['LM_Position'] == lm_pos][0]
                else:
                    true_ix = sess_dataframe.index[sess_dataframe['Position'] == lm_pos][0]
                true_pos = sess_dataframe['Position'].loc[true_ix]
                # Only licks after the release
                licks_after_release = lick_position[lick_times >= release_time]
                if np.any((licks_after_release > true_pos) & (licks_after_release < (true_pos + lm_size))):
                    licked_distractor[idx] = 1
            except IndexError:
                continue

    licked_all = np.zeros(len(release_df))
    rewarded_all = np.zeros(len(release_df))
    release_positions = release_df['Position'].to_numpy()
    for idx, pos in enumerate(release_positions):
        if 'LM_Count' in sess_dataframe.columns:
            true_ix = sess_dataframe.index[sess_dataframe['LM_Position'] == pos][0]
        else:
            if pos == 0:
                true_ix = sess_dataframe.index[0]  # handle case where first release is at position 0
            else:
                if pos == 0:
                    true_ix = sess_dataframe.index[0]  # handle case where first release is at position 0
                else:
                    true_ix = sess_dataframe.index[sess_dataframe['Position'] == pos][0]
        true_pos = sess_dataframe['Position'].loc[true_ix]
        licks = lick_position[lick_times >= release_df.index[idx]]
        rewards = reward_positions[reward_times >= release_df.index[idx]]
        if np.any((licks > (true_pos)) & (licks < (true_pos + lm_size))):
            licked_all[idx] = 1
        if np.any((rewards > (true_pos)) & (rewards < (true_pos + lm_size))):
            rewarded_all[idx] = 1

    hit_rate = np.sum(licked_target) / len(licked_target) if len(licked_target) > 0 else 0
    fa_rate = np.sum(licked_distractor) / len(licked_distractor) if len(licked_distractor) > 0 else 0
    
    # Adjust hit rate and fa rate to avoid infinity in d-prime calculation
    if hit_rate == 1:
        hit_rate = 0.99
    if hit_rate == 0:
        hit_rate = 0.01
    if fa_rate == 1:
        fa_rate = 0.99
    if fa_rate == 0:
        fa_rate = 0.01

    d_prime = np.log10(hit_rate/(1-hit_rate)) - np.log10(fa_rate/(1-fa_rate))

    return hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all

def extract_int(s: str) -> int:
    m = re.search(r'\d+', s)
    if m:
        return int(m.group())
    else:
        raise ValueError(f"No digits found in string: {s!r}")

def find_targets_distractors(sess_dataframe,ses_settings):
    
    lick_position, lick_times, reward_times, reward_positions, release_df = get_event_parsed(sess_dataframe, ses_settings)
    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)

    target_id = []
    target_positions = []
    for i in range(len(rew_odour)):
        test_int = extract_int(rew_odour[i])
        matches = release_df[release_df["Odour"] == test_int] # does released odour match with test_int
        pos = matches["Position"].tolist()

        target_id.extend([i] * len(pos))
        target_positions.extend(pos)

    distractor_id = []
    distractor_positions = []
    for i in range(len(non_rew_odour)):
        test_int = extract_int(non_rew_odour[i])
        matches = release_df[release_df["Odour"] == test_int] # does released odour match with test_int
        pos = matches["Position"].tolist()

        distractor_id.extend([i + len(rew_odour)] * len(pos)) # offset distractor IDs
        distractor_positions.extend(pos)
    
    all_release_positions = release_df["Position"].tolist()
    was_target = np.zeros(len(all_release_positions))
    lm_id = np.zeros(len(all_release_positions))
    for idx, pos in enumerate(all_release_positions):
        if pos in target_positions:
            was_target[idx] = 1
            lm_id[idx] = target_id[np.where(np.isclose(target_positions, pos))[0][0]]
        elif pos in distractor_positions:
            was_target[idx] = 0
            lm_id[idx] = distractor_id[np.where(np.isclose(distractor_positions, pos))[0][0]]   

    return target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id

def calc_transition_matrix(sess_dataframe,ses_settings):
    
    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    ideal_licks = get_ideal_performance(sess_dataframe,ses_settings)

    lick_sequence = lm_id[licked_all==1]
    num_landmarks = int(np.max(lm_id)) + 1
    ideal_sequence = lm_id[ideal_licks==1]
        
    transition_matrix = np.zeros((num_landmarks, num_landmarks))
    lick_tm = np.zeros((num_landmarks, num_landmarks))
    ideal_tm = np.zeros((num_landmarks, num_landmarks))
    for i in range(len(lick_sequence)-1):
        current_lm = int(lick_sequence[i])
        next_lm = int(lick_sequence[i+1])
        lick_tm[current_lm, next_lm] += 1
    for i in range(len(lm_id)-1):
        current_lm = int(lm_id[i])
        next_lm = int(lm_id[i+1])
        transition_matrix[current_lm, next_lm] += 1
    for i in range(len(ideal_sequence)-1):
        current_lm = int(ideal_sequence[i])
        next_lm = int(ideal_sequence[i+1])
        ideal_tm[current_lm, next_lm] += 1

    return transition_matrix, lick_tm, ideal_tm

def get_ideal_performance(sess_dataframe,ses_settings):

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    targets = np.unique(target_id)
    ideal_licks = np.zeros_like(lm_id)
    target_counter = 0
    for i in range(lm_id.shape[0]):

        if lm_id[i] == targets[target_counter]:
            ideal_licks[i] = 1  # ideal lick on target
            if target_counter < len(targets) - 1:
                target_counter += 1  # switch to the next target
            else:
                target_counter = 0  # reset to the first target
        else:
            ideal_licks[i] = 0  # no lick on distractor
    return ideal_licks

def calc_conditional_matrix(sess_dataframe,ses_settings):


    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    ideal_licks = get_ideal_performance(sess_dataframe,ses_settings)

    transition_prob = np.zeros((np.unique(target_id).shape[0], np.unique(lm_id).shape[0]))
    control_prob = np.zeros((np.unique(target_id).shape[0], np.unique(lm_id).shape[0])) 
    ideal_prob = np.zeros((np.unique(target_id).shape[0], np.unique(lm_id).shape[0]))
    licked_lm_ix = np.where(licked_all == 1)[0]
    controlled_lm_ix = np.where(was_target == 1)[0]

    for g in range(np.unique(target_id).shape[0]):
        rewards = np.intersect1d(np.where(rewarded_all == 1)[0],np.where(lm_id == g)[0])
        for i,reward in enumerate(rewards):
            if i == len(rewards)-1:
                break
            next_lick_index = licked_lm_ix[licked_lm_ix>reward][0]
            next_control_index = controlled_lm_ix[controlled_lm_ix>reward][0]
            next_lm = lm_id[next_lick_index].astype(int)
            next_control_lm = lm_id[next_control_index].astype(int)
            transition_prob[g,next_lm] += 1
            control_prob[g,next_control_lm] += 1
    
    for g in range(np.unique(target_id).shape[0]):
        ideal_rewards = np.intersect1d(np.where(ideal_licks == 1)[0],np.where(lm_id == g)[0])
        for i,ideal_reward in enumerate(ideal_rewards):
            if i == len(ideal_rewards)-1:
                break
            next_ideal_index = np.where(ideal_licks == 1)[0][np.where(np.where(ideal_licks == 1)[0]>ideal_reward)[0][0]]
            next_ideal_lm = lm_id[next_ideal_index].astype(int)
            ideal_prob[g,next_ideal_lm] += 1
    return transition_prob, control_prob, ideal_prob

def calc_stable_conditional_matrix_new(sess_dataframe,ses_settings):

    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)

    transition_matrix = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    random_matrix = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    control_matrix = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    ideal_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    licked_lm_ix = np.where(licked_all == 1)[0]
    all_lms = np.concatenate([lm_ids]* (licked_all.shape[0] // lm_ids.shape[0] + 1))[:licked_all.shape[0]]
    controlled_lm_ix = np.where(np.isin(all_lms, goals))[0]
    lick_sequence = all_lms[licked_lm_ix]
    control_sequence = all_lms[controlled_lm_ix]

    for g in range(np.unique(goals).shape[0]):
        goal = goals[g]
        rewards = np.intersect1d(np.where(rewarded_all == 1)[0],np.where(all_lms == goal)[0])
        #kick out last reward to avoid index error
        rewards = rewards[:-1]
        list_ix = np.where(np.isin(licked_lm_ix,rewards))[0]
        control_ix = np.where(np.isin(controlled_lm_ix,rewards))[0]
        next_licks = lick_sequence[list_ix + 1]
        next_controls = control_sequence[control_ix + 1]
        for next_lm in next_licks:
            transition_matrix[g,next_lm] += 1
        for next_lm in next_controls:
            control_matrix[g,next_lm] += 1


    transition_prob = transition_matrix / np.sum(transition_matrix, axis=1, keepdims=True)

    control_prob = control_matrix / np.sum(control_matrix, axis=1, keepdims=True)
    for g in range(np.unique(goals).shape[0]):
        goal = goals[g]
        goal_rate = np.sum(lick_sequence == goal) / np.sum(all_lms == goal)
        control_prob[g] = control_prob[g] * goal_rate

    n_shuff = 100
    random_prob = np.zeros((n_shuff, np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    for s in range(n_shuff):
        np.random.shuffle(lick_sequence)
        for g in range(np.unique(goals).shape[0]):
            goal = goals[g]
            rewards = np.intersect1d(np.where(rewarded_all == 1)[0],np.where(all_lms == goal)[0])
            rewards = rewards[:-1]
            list_ix = np.where(np.isin(licked_lm_ix,rewards))[0]
            next_licks = lick_sequence[list_ix + 1]
            for next_lm in next_licks:
                random_matrix[g,next_lm] += 1
        random_prob[s] = random_matrix / np.sum(random_matrix, axis=1, keepdims=True)
        random_matrix[:] = 0  # reset for next shuffle
    random_prob_all = np.mean(random_prob, axis=0)

    for g in range(np.unique(goals).shape[0]):
        next_goal = goals[g+1] if g+1 < len(goals) else goals[0]
        ideal_prob[g,next_goal] += 1

    return transition_prob, control_prob,random_prob_all, ideal_prob

def calc_stable_conditional_matrix(sess_dataframe,ses_settings):

    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)

    transition_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    control_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    ideal_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    licked_lm_ix = np.where(licked_all == 1)[0]
    all_lms = np.concatenate([lm_ids]* (licked_all.shape[0] // lm_ids.shape[0] + 1))[:licked_all.shape[0]]
    controlled_lm_ix = np.where(np.isin(all_lms, goals))[0]
    was_target = np.zeros_like(all_lms)
    for i in range(all_lms.shape[0]):
        if all_lms[i] in goals:
            match_id = goals.index(all_lms[i])
            was_target[i] = match_id + 1  #start from 1

    for g in range(np.unique(goals).shape[0]):
        goal = goals[g]
        rewards = np.intersect1d(np.where(rewarded_all == 1)[0],np.where(all_lms == goal)[0])
        for i,reward in enumerate(rewards):
            if i == len(rewards)-1:
                break
            next_lick_index = licked_lm_ix[licked_lm_ix>reward][0]
            next_control_index = controlled_lm_ix[controlled_lm_ix>reward][0]
            next_lm = all_lms[next_lick_index].astype(int)
            next_control_lm = all_lms[next_control_index].astype(int)
            transition_prob[g,next_lm] += 1
            control_prob[g,next_control_lm] += 1

    for g in range(np.unique(goals).shape[0]):
        next_goal = goals[g+1] if g+1 < len(goals) else goals[0]
        ideal_prob[g,next_goal] += 1

    return transition_prob, control_prob, ideal_prob

def plot_transition_matrix(sess_dataframe,ses_settings):

    transition_matrix, lick_tm, ideal_tm = calc_transition_matrix(sess_dataframe,ses_settings)
    n_lms = transition_matrix.shape[0]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(transition_matrix, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, np.max(transition_matrix))
    plt.title('Stimulus Transition Matrix')
    plt.xlabel('Next Landmark ID')
    plt.ylabel('Current Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_lms)])

    plt.subplot(1, 3, 2)
    plt.imshow(lick_tm, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, np.max(lick_tm))
    plt.title('Lick Transition Matrix')
    plt.xlabel('Next Landmark ID')
    plt.ylabel('Current Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_lms)])

    plt.subplot(1, 3, 3)
    plt.imshow(ideal_tm, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, np.max(ideal_tm))
    plt.title('Ideal Transition Matrix')
    plt.xlabel('Next Landmark ID')
    plt.ylabel('Current Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_lms)])

    plt.tight_layout()
    plt.show()

def plot_conditional_matrix(sess_dataframe,ses_settings):

    transition_prob, control_prob, ideal_prob = calc_conditional_matrix(sess_dataframe,ses_settings)
    max_val = max(np.max(transition_prob), np.max(control_prob), np.max(ideal_prob))
    n_goals = transition_prob.shape[0]
    n_lms = transition_prob.shape[1]
    if n_goals == 3:
        y_labels = ['A', 'B', 'C']
        x_labels = [str(i) for i in range(n_lms)]
    elif n_goals == 4:
        y_labels = ['A', 'B', 'C', 'D']
        x_labels = [str(i) for i in range(n_lms)]
    else:
        y_labels = [str(i) for i in range(n_goals)]
        x_labels = [str(i) for i in range(n_lms)]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(transition_prob, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, max_val)
    plt.title('Transition Probability Matrix (Licked)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)], x_labels)
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 3, 2)
    plt.imshow(control_prob, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, max_val)
    plt.title('Control Probability Matrix (All Targets)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)], x_labels)
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 3, 3)
    plt.imshow(ideal_prob, cmap='viridis', interpolation='none')
    plt.colorbar()
    plt.clim(0, max_val)
    plt.title('Ideal Probability Matrix')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)], x_labels)
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.tight_layout()
    plt.show()

def plot_stable_conditional_matrix(sess_dataframe,ses_settings):

    transition_prob, control_prob, ideal_prob = calc_stable_conditional_matrix(sess_dataframe,ses_settings)
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    max_val = max(np.max(transition_prob), np.max(control_prob), np.max(ideal_prob))
    n_goals = transition_prob.shape[0]
    n_lms = transition_prob.shape[1]
    if n_goals == 3:
        y_labels = ['A', 'B', 'C']
    elif n_goals == 4:
        y_labels = goals
    else:
        y_labels = [str(i) for i in range(n_goals)]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 3, 1)
    im = plt.imshow(transition_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, max_val)
    plt.title('Transition Probability Matrix (Licked)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 3, 2)
    im = plt.imshow(control_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, max_val)
    plt.title('Control Probability Matrix (All Targets)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 3, 3)
    im = plt.imshow(ideal_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, 1)
    plt.title('Ideal Probability Matrix')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.tight_layout()
    plt.show()

def plot_stable_conditional_matrix_new(sess_dataframe,ses_settings):

    transition_prob, control_prob,random_prob_all, ideal_prob = calc_stable_conditional_matrix_new(sess_dataframe,ses_settings)
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    max_val = max(np.max(transition_prob), np.max(control_prob), np.max(ideal_prob))
    n_goals = transition_prob.shape[0]
    n_lms = transition_prob.shape[1]
    if n_goals == 3:
        y_labels = ['A', 'B', 'C']
    elif n_goals == 4:
        y_labels = goals
    else:
        y_labels = [str(i) for i in range(n_goals)]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 4, 1)
    im = plt.imshow(transition_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, max_val)
    plt.title('Transition Probability Matrix (Licked)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 4, 2)
    im = plt.imshow(ideal_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, 1)
    plt.title('Ideal Probability Matrix')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 4, 3)
    im = plt.imshow(control_prob, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, max_val)
    plt.title('Control Probability Matrix (All Targets)')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.subplot(1, 4, 4)
    im = plt.imshow(random_prob_all, cmap='viridis', interpolation='none')
    plt.colorbar(im,fraction=0.02, pad=0.04)
    plt.clim(0, 1)
    plt.title('Random target Matrix')
    plt.xlabel('Next Landmark ID')
    plt.xticks([i for i in range(n_lms)])
    plt.yticks([i for i in range(n_goals)], y_labels)
    plt.ylabel('Goal ID')

    plt.tight_layout()
    plt.show()

def calc_seq_fraction(sess_dataframe,ses_settings,test='transition'):
    
    transition_prob, control_prob, ideal_prob = calc_conditional_matrix(sess_dataframe,ses_settings)

    if test == 'transition':
        test_prob = transition_prob
    elif test == 'control':
        test_prob = control_prob
    elif test == 'ideal':
        test_prob = ideal_prob
    else:
        raise ValueError("Invalid test type. Choose from 'transition', 'control', or 'ideal'.")

    aa_prob = test_prob[0,0]
    ab_prob = test_prob[0,1]
    ac_prob = test_prob[0,2]
    bb_prob = test_prob[1,1]
    bc_prob = test_prob[1,2]
    ba_prob = test_prob[1,0]
    ca_prob = test_prob[2,0]
    cb_prob = test_prob[2,1]
    cc_prob = test_prob[2,2]

    perf_a = safe_divide(ab_prob, np.sum(test_prob[0,:3])) #ignore distractor column(s)
    perf_b = safe_divide(bc_prob, np.sum(test_prob[1,:3]))
    perf_c = safe_divide(ca_prob, np.sum(test_prob[2,:3]))

    performance = np.mean([perf_a, perf_b, perf_c])

    return performance, perf_a, perf_b, perf_c

def plot_seq_fraction(sess_dataframe,ses_settings,test='transition'):

    performance, perf_a, perf_b, perf_c = calc_seq_fraction(sess_dataframe,ses_settings,test='transition')
    perf_ctrl, perf_a_ctrl, perf_b_ctrl, perf_c_ctrl = calc_seq_fraction(sess_dataframe,ses_settings,test='control')

    plt.figure(figsize=(6, 4))
    plt.bar(['A->B', 'B->C', 'C->A'], [perf_a, perf_b, perf_c], color=['blue', 'orange', 'green'])
    #add a dashed bar plot for control
    plt.bar(['A->B', 'B->C', 'C->A'], [perf_a_ctrl, perf_b_ctrl, perf_c_ctrl], color=['blue', 'orange', 'green'], alpha=0.3, hatch='//')
    plt.ylim(0, 1)
    plt.ylabel('Fraction of Correct Transitions')
    plt.title('Sequencing Performance per Transition')
    plt.show()

    print(f'Sequencing Performance: {performance*100:.2f}%')
    print(f'Control Performance: {perf_ctrl*100:.2f}%')

    return performance

def safe_divide(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # result has same shape as a
    out = np.full_like(a, np.nan, dtype=float)

    # numpy handles broadcasting for where= and division
    np.divide(a, b, out=out, where=(b != 0))

    return out

def calc_stable_seq_fraction(sess_dataframe, ses_settings, test='transition'):
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    transition_prob, control_prob, ideal_prob = calc_stable_conditional_matrix(sess_dataframe, ses_settings)
    
    n_goals = len(goals)
    
    if test == 'transition':
        test_prob = transition_prob
    elif test == 'control':
        test_prob = control_prob
    elif test == 'ideal':
        test_prob = ideal_prob
    else:
        raise ValueError("Invalid test type. Choose from 'transition', 'control', or 'ideal'.")
    
   
    perf_list = []
    for i in range(n_goals):
        next_goal_idx = (i + 1) % n_goals  # Wrap around to first goal
        next_goal = goals[next_goal_idx]
        
        perf = safe_divide(test_prob[i, next_goal], np.sum(test_prob[i, :]))
        perf_list.append(perf)
    
    performance = np.nanmean(perf_list)
    
    return performance, *perf_list  # Extract individual performances

# Did not adapt Calc- or Plot- _stable_seq_fraction_NEW < functions yet for number of landmarks in different corrs as they may be restructured
def calc_stable_seq_fraction_new(sess_dataframe,ses_settings,test='transition'):

    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    transition_prob, control_prob,random_prob_all, ideal_prob = calc_stable_conditional_matrix_new(sess_dataframe,ses_settings)

    n_goals = len(goals)

    if test == 'transition':
        test_prob = transition_prob
    elif test == 'control':
        test_prob = control_prob
    elif test == 'random':
        test_prob = random_prob_all
    elif test == 'ideal':
        test_prob = ideal_prob
    else:
        raise ValueError("Invalid test type. Choose from 'transition', 'control', 'random', or 'ideal'.")

    perf_list = []
    for i in range(n_goals):
        next_goal_idx = (i + 1) % n_goals  # Wrap around to first goal
        next_goal = goals[next_goal_idx]
        
        perf = safe_divide(test_prob[i, next_goal], np.sum(test_prob[i, :]))
        perf_list.append(perf)
    
    performance = np.nanmean(perf_list)

    return performance, *perf_list

def plot_stable_seq_fraction(sess_dataframe, ses_settings, test='transition'):
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    n_goals = len(goals)
    
    # True perf
    perf_results = calc_stable_seq_fraction(sess_dataframe, ses_settings, test='transition')
    performance = perf_results[0]
    perf_individual = perf_results[1:]
    
    # Chance perf
    perf_ctrl_results = calc_stable_seq_fraction(sess_dataframe, ses_settings, test='control')
    perf_ctrl = perf_ctrl_results[0]
    perf_ctrl_individual = perf_ctrl_results[1:]
    
    # Create labels dynamically based on number of goals
    if n_goals == 3:
        labels = ['A→B', 'B→C', 'C→A']
        colors = ['blue', 'orange', 'green']
    elif n_goals == 4:
        labels = ['A→B', 'B→C', 'C→D', 'D→A']
        colors = ['blue', 'orange', 'green', 'purple']
    else:
        # For any other number, use generic labels
        goal_names = [chr(65 + i) for i in range(n_goals)]  # A, B, C, D, E, ...
        labels = [f'{goal_names[i]}→{goal_names[(i+1) % n_goals]}' for i in range(n_goals)]
        colors = plt.cm.tab10(np.linspace(0, 1, n_goals))  # Use colormap for many goals
    
    plt.figure(figsize=(min(10, 2 * n_goals), 4))
    x_pos = np.arange(n_goals)
    
    plt.bar(x_pos, perf_individual, color=colors, label='Licked')
    plt.bar(x_pos, perf_ctrl_individual, color=colors, alpha=0.3, hatch='//', label='Control')
    
    plt.xticks(x_pos, labels)
    plt.ylim(0, 1)
    plt.ylabel('Fraction of Correct Transitions')
    plt.title('Sequencing Performance per Transition')
    
    perf_proxy = mpatches.Patch(facecolor="white", edgecolor="black", label="True")
    perf_ctrl_proxy = mpatches.Patch(facecolor="white", edgecolor="black", hatch="//", label="Control")

    plt.legend(handles=[perf_proxy,  perf_ctrl_proxy],
    facecolor="white",
    edgecolor="black",
    framealpha=1
    )
    plt.tight_layout()
    plt.show()
    
    # Print results
    perf_str = ', '.join([f'{p*100:.2f}%' for p in perf_individual])
    ctrl_str = ', '.join([f'{p*100:.2f}%' for p in perf_ctrl_individual])
    print(f'True Sequencing Performance: {performance*100:.2f}%, ({perf_str})')
    print(f'Control Performance: {perf_ctrl*100:.2f}%, ({ctrl_str})')

def plot_stable_seq_fraction_new(sess_dataframe,ses_settings):

    n_goals = len(parse_stable_goal_ids(ses_settings)[0])

    # True perf
    perf_results = calc_stable_seq_fraction_new(sess_dataframe, ses_settings, test='transition')
    performance = perf_results[0]
    perf_individual = perf_results[1:]
    
    # Chance perf
    perf_ctrl_results = calc_stable_seq_fraction_new(sess_dataframe, ses_settings, test='control')
    perf_ctrl = perf_ctrl_results[0]
    perf_ctrl_individual = perf_ctrl_results[1:]

    # Random perf
    perf_rand_results = calc_stable_seq_fraction_new(sess_dataframe, ses_settings, test='random')
    perf_rand = perf_rand_results[0]
    perf_rand_individual = perf_rand_results[1:]
    
    # Create labels dynamically based on number of goals
    if n_goals == 3:
        labels = ['A→B', 'B→C', 'C→A']
        colors = ['blue', 'orange', 'green']
    elif n_goals == 4:
        labels = ['A→B', 'B→C', 'C→D', 'D→A']
        colors = ['blue', 'orange', 'green', 'purple']
    else:
        # For any other number, use generic labels
        goal_names = [chr(65 + i) for i in range(n_goals)]  # A, B, C, D, E, ...
        labels = [f'{goal_names[i]}→{goal_names[(i+1) % n_goals]}' for i in range(n_goals)]
        colors = plt.cm.tab10(np.linspace(0, 1, n_goals))  # Use colormap for many goals
    
    plt.figure(figsize=(min(10, 2 * n_goals), 4))
    x_pos = np.arange(n_goals)
    
    plt.bar(x_pos, perf_individual, color=colors, label='Licked')
    plt.bar(x_pos, perf_ctrl_individual, color=colors, alpha=0.3, hatch='//', label='Control')
    plt.bar(x_pos, perf_rand_individual, color=colors, alpha=0.2, hatch='..', label='Random')
    
    plt.xticks(x_pos, labels)
    plt.ylim(0, 1)
    plt.ylabel('Fraction of Correct Transitions')
    plt.title('Sequencing Performance per Transition')


    # Print results
    perf_str = ', '.join([f'{p*100:.2f}%' for p in perf_individual])
    ctrl_str = ', '.join([f'{p*100:.2f}%' for p in perf_ctrl_individual])
    rand_str = ', '.join([f'{p*100:.2f}%' for p in perf_rand_individual])
    print(f'True Sequencing Performance: {performance*100:.2f}%, ({perf_str})')
    print(f'Control Performance: {perf_ctrl*100:.2f}%, ({ctrl_str})')
    print(f'Random Performance: {perf_rand*100:.2f}%, ({rand_str})')

def plot_switch_stay_AB(sess_dataframe,ses_settings):

    transition_prob, control_prob = calc_conditional_matrix(sess_dataframe,ses_settings)
    switch_prob = [transition_prob[i,i+1] for i in range(transition_prob.shape[0]-1)]
    stay_prob = [transition_prob[i,i] for i in range(transition_prob.shape[0]-1)]

    control_switch_prob = [control_prob[i,i+1] for i in range(control_prob.shape[0]-1)]
    control_stay_prob = [control_prob[i,i] for i in range(control_prob.shape[0]-1)]

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.bar([0, 1], [np.mean(control_switch_prob), np.mean(control_stay_prob)], color=['blue', 'orange'])
    plt.xticks([0, 1], ['Switch', 'Stay'])
    plt.ylabel('Probability')
    plt.title('Control Switch vs Stay Probability')
    plt.subplot(1, 2, 2)
    plt.bar([0, 1], [np.mean(switch_prob), np.mean(stay_prob)], color=['blue', 'orange'])
    plt.xticks([0, 1], ['Switch', 'Stay'])
    plt.ylabel('Probability')
    plt.title('Switch vs Stay Probability')
    plt.show()

def plot_sequencing_ABC(sess_dataframe,ses_settings):
    transition_prob, control_prob, ideal_prob = calc_conditional_matrix(sess_dataframe,ses_settings)

    ab_prob = transition_prob[0,1]
    ac_prob = transition_prob[0,2]
    bc_prob = transition_prob[1,2]
    ba_prob = transition_prob[1,0]
    ca_prob = transition_prob[2,0]
    cb_prob = transition_prob[2,1]

    correct_seq = np.mean([ab_prob, bc_prob, ca_prob])
    incorrect_seq = np.mean([ac_prob, ba_prob, cb_prob])

    ctrl_ab_prob = control_prob[0,1]
    ctrl_ac_prob = control_prob[0,2]
    ctrl_bc_prob = control_prob[1,2]
    ctrl_ba_prob = control_prob[1,0]
    ctrl_ca_prob = control_prob[2,0]
    ctrl_cb_prob = control_prob[2,1]
    ctrl_correct_seq = np.mean([ctrl_ab_prob, ctrl_bc_prob, ctrl_ca_prob])
    ctrl_incorrect_seq = np.mean([ctrl_ac_prob, ctrl_ba_prob, ctrl_cb_prob])

    ideal_ab_prob = ideal_prob[0,1]
    ideal_ac_prob = ideal_prob[0,2]
    ideal_bc_prob = ideal_prob[1,2]
    ideal_ba_prob = ideal_prob[1,0]
    ideal_ca_prob = ideal_prob[2,0]
    ideal_cb_prob = ideal_prob[2,1]
    ideal_correct_seq = np.mean([ideal_ab_prob, ideal_bc_prob, ideal_ca_prob])
    ideal_incorrect_seq = np.mean([ideal_ac_prob, ideal_ba_prob, ideal_cb_prob])

    #Calculate the maximum value across all data to set consistent y-axis max
    all_values = [correct_seq, incorrect_seq, ctrl_correct_seq, ctrl_incorrect_seq, 
                  ideal_correct_seq, ideal_incorrect_seq]
    y_max = max(all_values) * 1.1  #Add 10% padding at the top for space

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 3, 1)
    plt.bar([0, 1], [correct_seq, incorrect_seq], color=['green', 'red'])
    plt.title('Lick Sequence')
    plt.xticks([0, 1], ['Correct', 'Incorrect'])
    plt.ylim(0, y_max)  
    
    plt.subplot(1, 3, 2)
    plt.bar([0, 1], [ctrl_correct_seq, ctrl_incorrect_seq], color=['green', 'red'])
    plt.title('Control Sequence')
    plt.xticks([0, 1], ['Correct', 'Incorrect'])
    plt.ylim(0, y_max)  
    
    plt.subplot(1, 3, 3)
    plt.bar([0, 1], [ideal_correct_seq, ideal_incorrect_seq], color=['green', 'red'])
    plt.title('Ideal Sequence')
    plt.xticks([0, 1], ['Correct', 'Incorrect'])
    plt.ylim(0, y_max)  
    
    plt.tight_layout()
    plt.show()

def print_sess_summary(sess_dataframe,ses_settings):

    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)

    print(f'Session Summary:')
    print(f"Total Licks: {sess_dataframe['Licks'].sum()}")
    print(f"Total Landmarks: {licked_all.shape[0]}")
    print(f"Total Rewards: {sess_dataframe['Rewards'].notna().sum()}")
    print(f'Hit Rate: {hit_rate*100:.2f}%, False Alarm Rate: {fa_rate*100:.2f}%, D-prime: {d_prime:.2f}')
    print(f'Targets Licked: {np.sum(licked_target).astype(int)} of {len(licked_target)}, Distractors Licked: {np.sum(licked_distractor).astype(int)} of {len(licked_distractor)}')
    print(f'rewarded odours: {rew_odour}, rewarded textures: {rew_texture}')
    print(f'non-rewarded odours: {non_rew_odour}, non-rewarded textures: {non_rew_texture}')

def plot_lick_lm(sess_dataframe,ses_settings):

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)

    was_target = was_target[:,np.newaxis]
    licked_all = licked_all[:,np.newaxis]
    lm_id = lm_id[:,np.newaxis]
    plt.figure(figsize=(10,4))
    plt.subplot(3, 1, 1)
    plt.imshow(was_target.T, aspect='auto', cmap='viridis')
    plt.clim(0, 1)
    plt.title('Was Target')
    #invert color map for better visibility
    plt.subplot(3, 1, 2)
    plt.imshow(lm_id.T, aspect='auto', cmap='viridis_r')
    plt.clim(0, np.max(lm_id))
    plt.title('Landmark ID')
    plt.subplot(3, 1, 3)
    plt.imshow(licked_all.T, aspect='auto', cmap='viridis')
    plt.clim(0, 1)
    plt.title('Licked All')
    plt.tight_layout()
    plt.show()

def plot_full_corr(sess_dataframe,ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)  # ADD THIS LINE
    
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    all_lms = np.concatenate([lm_ids]* (licked_all.shape[0] // lm_ids.shape[0] + 1))[:licked_all.shape[0]]
    was_target = np.zeros_like(all_lms)
    for i in range(all_lms.shape[0]):
        if all_lms[i] in goals:
            match_id = goals.index(all_lms[i])
            was_target[i] = match_id + 1

    # Replaced instances harcoded for 10 LMs with n_landmarks 
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)
    if rewarded_all.shape[0] % n_landmarks != 0:
        rewarded_all = np.pad(rewarded_all, (0, n_landmarks - (rewarded_all.shape[0] % n_landmarks)), 'constant')
    rewarded_all_reshaped = rewarded_all.reshape(np.round(rewarded_all.shape[0] / n_landmarks).astype(int), n_landmarks)
    if was_target.shape[0] % n_landmarks != 0:
        was_target = np.pad(was_target, (0, n_landmarks - (was_target.shape[0] % n_landmarks)), 'constant')
    was_target_reshaped = was_target.reshape(np.round(was_target.shape[0] / n_landmarks).astype(int), n_landmarks)
    if all_lms.shape[0] % n_landmarks != 0:
        all_lms = np.pad(all_lms, (0, n_landmarks - (all_lms.shape[0] % n_landmarks)), 'constant')
    all_lms_reshaped = all_lms.reshape(np.round(all_lms.shape[0] / n_landmarks).astype(int), n_landmarks)

    plt.figure(figsize=(10,6))
    plt.subplot(3, 1, 1)
    plt.imshow(was_target_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, len(goals))
    plt.title('Landmark ID (Full Corridor)')
    plt.colorbar()
    plt.subplot(3, 1, 2)
    plt.imshow(licked_all_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, 1)
    plt.title('Licked All (Full Corridor)')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    plt.imshow(rewarded_all_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, 1)
    plt.title('Rewarded All (Full Corridor)')
    plt.colorbar()
    plt.tight_layout()
    plt.show()

def plot_full_corr_probe(sess_dataframe,ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)  # ADD THIS LINE
    
    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    num_goals = len(goals)
    #if we're using lm_ids, then the goals are indicated by 0,1,2 instead of their position
    goals = range(num_goals)  # Assuming goals are indexed from 0 to num_goals-1
    all_lms = lm_id.flatten()
    was_target = np.zeros_like(all_lms)
    for i in range(all_lms.shape[0]):
        if all_lms[i] in goals:
            match_id = goals.index(all_lms[i])
            was_target[i] = match_id + 1

    # Replaced instances harcoded for 10 LMs with n_landmarks 
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)
    if rewarded_all.shape[0] % n_landmarks != 0:
        rewarded_all = np.pad(rewarded_all, (0, n_landmarks - (rewarded_all.shape[0] % n_landmarks)), 'constant')
    rewarded_all_reshaped = rewarded_all.reshape(np.round(rewarded_all.shape[0] / n_landmarks).astype(int), n_landmarks)
    if was_target.shape[0] % n_landmarks != 0:
        was_target = np.pad(was_target, (0, n_landmarks - (was_target.shape[0] % n_landmarks)), 'constant')
    was_target_reshaped = was_target.reshape(np.round(was_target.shape[0] / n_landmarks).astype(int), n_landmarks)
    if all_lms.shape[0] % n_landmarks != 0:
        all_lms = np.pad(all_lms, (0, n_landmarks - (all_lms.shape[0] % n_landmarks)), 'constant')
    all_lms_reshaped = all_lms.reshape(np.round(all_lms.shape[0] / n_landmarks).astype(int), n_landmarks)

    plt.figure(figsize=(10,6))
    plt.subplot(3, 1, 1)
    plt.imshow(was_target_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, len(goals))
    plt.title('Landmark ID (Full Corridor)')
    plt.colorbar()
    plt.subplot(3, 1, 2)
    plt.imshow(licked_all_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, 1)
    plt.title('Licked All (Full Corridor)')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    plt.imshow(rewarded_all_reshaped, aspect='auto', cmap='viridis', interpolation='none')
    plt.clim(0, 1)
    plt.title('Rewarded All (Full Corridor)')
    plt.colorbar()
    plt.tight_layout()
    plt.show()

def identify_probe_laps(sess_dataframe, ses_settings):

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    trial_types = ses_settings['trial']
    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)
    num_landmarks = ses_settings.get('n_landmarks', 10)  # ADD THIS LINE

    #for each trial extract the lm sequence
    trial_type_seq = np.zeros((len(trial_types), len(trial_types[0]['trial']['landmarks'])), dtype=int)
    for trial_ix,trial in enumerate(trial_types):
        trial_lm_sequence = trial['trial']['landmarks']
        ids = []
        #check if the trial_lm_sequence is present in the lm_id sequence of the session dataframe
        for i in trial_lm_sequence:
            if i[0]['odour'] in rew_odour:
                ids.append(np.where(rew_odour == i[0]['odour'])[0][0])
            elif i[0]['odour'] in non_rew_odour:
                ids.append(np.where(non_rew_odour == i[0]['odour'])[0][0] + len(rew_odour))
        trial_type_seq[trial_ix, :len(ids)] = ids

    if lm_id.shape[0] % num_landmarks != 0:
        lm_id = np.pad(lm_id, (0, num_landmarks - (lm_id.shape[0] % num_landmarks)), 'constant')
    lm_id_reshaped = lm_id.reshape(-1, num_landmarks)
    
    lap_type = np.zeros(lm_id_reshaped.shape[0])
    for i in range(lm_id_reshaped.shape[0]):
        for j in range(len(trial_type_seq)):
            if np.array_equal(trial_type_seq[j,:], lm_id_reshaped[i,:]):
                lap_type[i] = j
    
    return lap_type

            


def plot_sw_hit_fa(sess_dataframe,ses_settings,window=10):

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe,ses_settings)
    hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)

    hit_rate_window = np.zeros(len(licked_all)-window)
    false_alarm_rate_window = np.zeros(len(licked_all)-window)
    for i in range(len(licked_all)-window):
        all_window_goals = sum(was_target[i:i+window])
        all_window_distractors = window - all_window_goals
        hit_rate_window[i] = safe_divide(np.sum(licked_all[i:i+window][was_target[i:i+window]==1]), all_window_goals)
        false_alarm_rate_window[i] = safe_divide(np.sum(licked_all[i:i+window][was_target[i:i+window]==0]), all_window_distractors)

    plt.figure(figsize=(10,2))
    plt.plot(hit_rate_window, label='Hit Rate', color='g')
    plt.plot(false_alarm_rate_window, label='False Alarm Rate', color='r')
    plt.xlabel('Landmark')
    plt.ylabel('Rate')
    plt.legend()
    plt.title('Sliding window Hit and False Alarm rates')
    plt.show()

def calculate_corr_length(ses_settings):
    trial = get_trial_settings(ses_settings)
    landmarks = trial['landmarks']
    if len(trial['offsets']) == 1:
        offset = trial['offsets'][0]
    else:
        print("Cannot compute corridor lengths when offsets are randomised")

    sum_length = 0
    for lm in landmarks:
        sum_length += lm[0]['size']
        sum_length += offset
    return sum_length

def divide_laps(sess_dataframe, ses_settings):

    # Divide the session dataframe into laps based on the position and corridor length

    corridor_length = calculate_corr_length(ses_settings)
    num_laps = int(np.ceil(sess_dataframe['Position'].max() / corridor_length))

    #for each position, determine which lap it belongs to - does not work because position is shorter than corridor length should be.. 
    # sess_dataframe['Lap'] = (sess_dataframe['Position'] // corridor_length).astype(int)

    #find indices where the first odour of the next lap is reached
    release_indices = sess_dataframe.index[sess_dataframe['Events'] == 'release: odour14'].tolist()
    sess_dataframe['Lap'] = np.zeros(len(sess_dataframe), dtype=int)
    if len(release_indices) < num_laps:
        print(f"Warning: Number of release events ({len(release_indices)}) is less than expected number of laps ({num_laps}). Some release is missing - CHECK.")


    corridor_flips = []
    for i in range(1, int((sess_dataframe['Position'].max() / corridor_length)) + 1):
        flip_index = sess_dataframe.index[sess_dataframe['Position'] >= i * corridor_length][0]
        corridor_flips.append(flip_index)
    corridor_flips = sess_dataframe.index[0:1].tolist() + corridor_flips  # Add the starting index for the first corridor flip
    select_indices = []
    count = 0
    for i in range(1, num_laps):
        if i - count >= len(release_indices):
            min_index = corridor_flips[i]
        else:
            #select the smaller index either release_indices or corridor_flips for each corridor flip
            min_index = min(release_indices[i-count], corridor_flips[i]) 
            if min_index == corridor_flips[i]:
                count += 1
        select_indices.append(min_index)

    for i in range(1,num_laps):
        if i < num_laps - 1:
            sess_dataframe.loc[select_indices[i-1]:select_indices[i], 'Lap'] = i
        else:
            sess_dataframe.loc[select_indices[i-1]:, 'Lap'] = i

    return num_laps, sess_dataframe

def calc_laps_needed(ses_settings):

    goals,lm_ids = parse_stable_goal_ids(ses_settings)
    laps_needed = 1

    for i in range(len(goals)-1):
        if goals[i+1] - goals[i] < 0:
            laps_needed += 1
    if goals[0] - goals[-1] > 0:
        laps_needed -= 1

    return laps_needed

def give_state_id(sess_dataframe,ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)  # ADD THIS LINE
    
    goals,lm_ids = parse_stable_goal_ids(ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    
    # Replaced instances harcoded for 10 LMs with n_landmarks
    if rewarded_all.shape[0] % n_landmarks != 0:
        rewarded_all = np.pad(rewarded_all, (0, n_landmarks - (rewarded_all.shape[0] % n_landmarks)), 'constant')
    rewarded_all_reshaped = rewarded_all.reshape(np.round(rewarded_all.shape[0] / n_landmarks).astype(int), n_landmarks)

    num_lms = len(lm_ids)
    num_laps, sess_dataframe = divide_laps(sess_dataframe, ses_settings)
    state_id = np.zeros(len(rewarded_all_reshaped), dtype=int)
    state_id[0] = 0

    if laps_needed == 2:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 2:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
        else:
            defining_goal_1 = goals[flips[0]]
            if goals[-1] - goals[0] > 0:
                defining_goal_2 = goals[-1]
            else:
                defining_goal_2 = goals[2]

        for i in range(0,len(rewarded_all_reshaped)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1
            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 0
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]

    elif laps_needed == 3:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 3:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            defining_goal_3 = goals[flips[2]]
        else:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            if goals[-1] - goals[0] > 0:
                defining_goal_3 = goals[-1]
            else:
                defining_goal_3 = goals[2]

        for i in range(0,len(rewarded_all_reshaped)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1
            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 2
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 1:
                state_id[i+1] = 0
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 0:
                state_id[i+1] = state_id[i]

    return state_id

def plot_licks_per_trialtype(sess_dataframe, ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)  
    
    lap_id = identify_probe_laps(sess_dataframe, ses_settings)
    state_id = give_state_id(sess_dataframe,ses_settings)
    hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    
    # Replaced instances harcoded for 10 LMs with n_landmarks
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)

 
    for i in range(int(np.max(lap_id))+1):
        plt.figure(figsize=(10,2))
        for j in range(int(np.max(state_id))+1):
            licks_per_state = licked_all_reshaped[np.where((lap_id == i) & (state_id == j))[0],:]
            state_hist = np.sum(licks_per_state,axis=0)/licks_per_state.shape[0]
            plt.plot(state_hist, label=f'Lap {i+1} State {j+1}')
            plt.legend()
            plt.xlabel('Landmark')
            plt.ylabel('Fraction of Licks')
            plt.title(f'Licks per State/Lap for Trial Type {i+1}')
        plt.show()

def plot_licks_per_state(sess_dataframe, ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)  
    
    state_id = give_state_id(sess_dataframe,ses_settings)
    hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    
    # Replaced instances harcoded for 10 LMs with n_landmarks
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)

    if laps_needed == 2:
        state1_laps = licked_all_reshaped[np.where(state_id == 0)[0],:]
        state2_laps = licked_all_reshaped[np.where(state_id == 1)[0],:]
        state1_hist = np.sum(state1_laps,axis=0)/state1_laps.shape[0]
        state2_hist = np.sum(state2_laps,axis=0)/state2_laps.shape[0]
    elif laps_needed == 3:
        state1_laps = licked_all_reshaped[np.where(state_id == 0)[0],:]
        state2_laps = licked_all_reshaped[np.where(state_id == 1)[0],:]
        state3_laps = licked_all_reshaped[np.where(state_id == 2)[0],:]
        state1_hist = np.sum(state1_laps,axis=0)/state1_laps.shape[0]
        state2_hist = np.sum(state2_laps,axis=0)/state2_laps.shape[0]
        state3_hist = np.sum(state3_laps,axis=0)/state3_laps.shape[0]

    plt.figure(figsize=(10,2))
    plt.plot(state1_hist, label='Lap1', color='g')
    plt.plot(state2_hist, label='Lap2', color='r')
    if laps_needed == 3:
        plt.plot(state3_hist, label='Lap3', color='y')
    plt.xlabel('Landmark')
    plt.ylabel('Fraction of Licks')
    plt.legend()
    plt.title('Licks per State/Lap')
    plt.show()

def plot_polar_licks_per_state(sess_dataframe, ses_settings,plot=True):
    n_landmarks = ses_settings.get('n_landmarks', 10)  # ADD THIS LINE
    
    state_id = give_state_id(sess_dataframe,ses_settings)
    hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    laps_needed = calc_laps_needed(ses_settings)

    state_output = {}
    
    # Replaced instances harcoded for 10 LMs with n_landmarks
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)

    if laps_needed == 2:
        state1_laps = licked_all_reshaped[np.where(state_id == 0)[0],:]
        state2_laps = licked_all_reshaped[np.where(state_id == 1)[0],:]
        state1_hist = np.sum(state1_laps,axis=0)/state1_laps.shape[0]
        state2_hist = np.sum(state2_laps,axis=0)/state2_laps.shape[0]
        state1_hist = np.append(state1_hist,state1_hist[0])
        state2_hist = np.append(state2_hist,state2_hist[0])
        state1_hist = np.interp(np.linspace(0,len(state1_hist)-1,100),np.arange(len(state1_hist)),state1_hist)
        state2_hist = np.interp(np.linspace(0,len(state2_hist)-1,100),np.arange(len(state2_hist)),state2_hist)
        state_output['Lap1'] = state1_hist
        state_output['Lap2'] = state2_hist
    elif laps_needed == 3:
        state1_laps = licked_all_reshaped[np.where(state_id == 0)[0],:]
        state2_laps = licked_all_reshaped[np.where(state_id == 1)[0],:]
        state3_laps = licked_all_reshaped[np.where(state_id == 2)[0],:]
        state1_hist = np.sum(state1_laps,axis=0)/state1_laps.shape[0]
        state2_hist = np.sum(state2_laps,axis=0)/state2_laps.shape[0]
        state3_hist = np.sum(state3_laps,axis=0)/state3_laps.shape[0]
        state1_hist = np.append(state1_hist,state1_hist[0])
        state2_hist = np.append(state2_hist,state2_hist[0])
        state3_hist = np.append(state3_hist,state3_hist[0])
        state1_hist = np.interp(np.linspace(0,len(state1_hist)-1,100),np.arange(len(state1_hist)),state1_hist)
        state2_hist = np.interp(np.linspace(0,len(state2_hist)-1,100),np.arange(len(state2_hist)),state2_hist)
        state3_hist = np.interp(np.linspace(0,len(state3_hist)-1,100),np.arange(len(state3_hist)),state3_hist)
        state_output['Lap1'] = state1_hist
        state_output['Lap2'] = state2_hist
        state_output['Lap3'] = state3_hist

    # Replaced instances harcoded for 10 LMs with n_landmarks
    angles = np.linspace(0, 2 * np.pi, len(state1_hist)-1, endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    
    if plot:
        plt.figure(figsize=(4,4))
        ax = plt.subplot(111, polar=True)
        ax.plot(angles, state1_hist, label='Lap1', color='g')
        ax.plot(angles, state2_hist, label='Lap2', color='r')
        if laps_needed == 3:
            ax.plot(angles, state3_hist, label='Lap3', color='y')
        ax.set_xticks(np.linspace(0, 2*np.pi, n_landmarks,endpoint=False))  # Replace 10 with n_landmarks
        ax.set_xticklabels([f'LM {i+1}' for i in range(n_landmarks)])  # Replace 10 with n_landmarks
        ax.set_title('Polar Plot of Licks per State/Lap')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.legend(loc='upper right')
    
        plt.show()

    return state_output

def calc_speed_per_lap(sess_dataframe, ses_settings):
    num_laps, sess_dataframe = divide_laps(sess_dataframe, ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    #max position is the max of all positions where lap id is 0
    max_position = sess_dataframe['Position'][sess_dataframe['Lap'] == 0].max()
    max_position = np.round(max_position).astype(int)

    bins = 50
    bin_edges = np.linspace(0, max_position, bins+1)
    speed_per_bin = np.zeros((num_laps, bins))
    for i in range(num_laps):
        lap_idx = np.where(sess_dataframe['Lap'] == i)[0]
        speed_per_lap = sess_dataframe['Treadmill'][lap_idx]
        lap_positions = sess_dataframe['Position'][lap_idx] - sess_dataframe['Position'][lap_idx].min()
        bin_ix = np.digitize(lap_positions, bin_edges)
        for j in range(bins):
            speed_per_bin[i,j] = np.mean(speed_per_lap[bin_ix == j])
    speed_per_bin = speed_per_bin[:,1:]
    av_speed_per_bin = np.nanmean(speed_per_bin, axis=0)
    std_speed_per_bin = np.nanstd(speed_per_bin, axis=0)
    sem_speed_per_bin = std_speed_per_bin/np.sqrt(num_laps)

    return speed_per_bin

def calc_lick_rate_per_lap(sess_dataframe, ses_settings):
    num_laps, sess_dataframe = divide_laps(sess_dataframe, ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    #max position is the max of all positions where lap id is 0
    max_position = sess_dataframe['Position'][sess_dataframe['Lap'] == 0].max()
    max_position = np.round(max_position).astype(int)

    bins = 160
    licks_per_bin = np.zeros((num_laps, bins))
    bin_edges = np.linspace(0, max_position, bins+1)
    #save lap_number as a variable with the same length as the position log
    for i in range(num_laps):
        lap_idx = np.where(sess_dataframe['Lap']==i)[0]
        #find overlapping values in lick_idx and lap_idx -> changed to thresholded_lick_idx
        overlap = np.intersect1d(np.where(sess_dataframe['Licks']), lap_idx)
        licks_per_lap = np.array(sess_dataframe['Position'].iloc[overlap] - sess_dataframe['Position'].iloc[lap_idx].min())
        licks_per_bin[i], _ = np.histogram(licks_per_lap, bins=bin_edges)

    return licks_per_bin

def plot_speed_per_state(sess_dataframe, ses_settings):

    speed_per_bin = calc_speed_per_lap(sess_dataframe, ses_settings)
    state_id = give_state_id(sess_dataframe,ses_settings)
    laps_needed = calc_laps_needed(ses_settings)

    if laps_needed == 2:
        state1_laps = speed_per_bin[np.where(state_id == 0)[0]]
        state2_laps = speed_per_bin[np.where(state_id == 1)[0]]
    elif laps_needed == 3:
        state1_laps = speed_per_bin[np.where(state_id == 0)[0]]
        state2_laps = speed_per_bin[np.where(state_id == 1)[0]]
        state3_laps = speed_per_bin[np.where(state_id == 2)[0]]

    state1_speed = np.nanmean(state1_laps, axis=0)
    state1_speed_sem = np.nanstd(state1_laps, axis=0)/np.sqrt(state1_laps.shape[0])
    state2_speed = np.nanmean(state2_laps, axis=0)
    state2_speed_sem = np.nanstd(state2_laps, axis=0)/np.sqrt(state2_laps.shape[0])
    if laps_needed == 3:
        state3_speed = np.nanmean(state3_laps, axis=0)
        state3_speed_sem = np.nanstd(state3_laps, axis=0)/np.sqrt(state3_laps.shape[0])
    
    plt.figure(figsize=(10,4))
    plt.plot(state1_speed, label='Lap1', color='g')
    plt.fill_between(range(state1_speed.shape[0]), state1_speed - state1_speed_sem, state1_speed + state1_speed_sem, color='g', alpha=0.3)
    plt.plot(state2_speed, label='Lap2', color='r')
    plt.fill_between(range(state2_speed.shape[0]), state2_speed - state2_speed_sem, state2_speed + state2_speed_sem, color='r', alpha=0.3)
    if laps_needed == 3:
        plt.plot(state3_speed, label='Lap3', color='y')
        plt.fill_between(range(state3_speed.shape[0]), state3_speed - state3_speed_sem, state3_speed + state3_speed_sem, color='y', alpha=0.3)
    plt.xlabel('Position Bin')
    plt.ylabel('Treadmill Speed')
    plt.legend()
    plt.title('Treadmill Speed per State/Lap')
    plt.show()


def calc_sw_state_ratio(sess_dataframe, ses_settings):
    n_landmarks = ses_settings.get('n_landmarks', 10)
    
    state_id = give_state_id(sess_dataframe, ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    num_laps, sess_dataframe = divide_laps(sess_dataframe, ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe, ses_settings)
    
    if licked_all.shape[0] % n_landmarks != 0:
        licked_all = np.pad(licked_all, (0, n_landmarks - (licked_all.shape[0] % n_landmarks)), 'constant')
    licked_all_reshaped = licked_all.reshape(np.round(licked_all.shape[0] / n_landmarks).astype(int), n_landmarks)
    
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    n_goals = len(goals)
    
    window = 10
    
    if laps_needed == 2:
        state1_sw = np.zeros([num_laps, n_landmarks])
        state2_sw = np.zeros([num_laps, n_landmarks])
        state_diff_1 = np.zeros([num_laps, n_landmarks])
        
        for i in range(num_laps):
            if i < window:
                state1_sw[i] = np.nan
                state2_sw[i] = np.nan
                state_diff_1[i] = np.nan
            else:
                lap_range = range(i-window, i)
                laps = licked_all_reshaped[lap_range]
                state1_laps = laps[np.where(state_id[lap_range] == 0)[0], :]
                state2_laps = laps[np.where(state_id[lap_range] == 1)[0], :]
                
                state1_sw[i] = safe_divide(np.sum(state1_laps, axis=0), state1_laps.shape[0])
                state2_sw[i] = safe_divide(np.sum(state2_laps, axis=0), state2_laps.shape[0])
                state_diff_1[i] = abs(state1_sw[i] - state2_sw[i])
        
        # Dynamically create switch-stay ratios for each goal
        sw_state_ratios = [state_diff_1[:, goals[i]] for i in range(n_goals)]
    
    elif laps_needed == 3:
        state1_sw = np.zeros([num_laps, n_landmarks])
        state2_sw = np.zeros([num_laps, n_landmarks])
        state3_sw = np.zeros([num_laps, n_landmarks])
        state_diff_1 = np.zeros([num_laps, n_landmarks])
        state_diff_2 = np.zeros([num_laps, n_landmarks])
        state_diff_3 = np.zeros([num_laps, n_landmarks])
        
        for i in range(num_laps):
            if i < window:
                state1_sw[i] = np.nan
                state2_sw[i] = np.nan
                state3_sw[i] = np.nan
                state_diff_1[i] = np.nan
                state_diff_2[i] = np.nan
                state_diff_3[i] = np.nan
            else:
                lap_range = range(i-window, i)
                laps = licked_all_reshaped[lap_range]
                state1_laps = laps[np.where(state_id[lap_range] == 0)[0], :]
                state2_laps = laps[np.where(state_id[lap_range] == 1)[0], :]
                state3_laps = laps[np.where(state_id[lap_range] == 2)[0], :]
                
                state1_sw[i] = np.sum(state1_laps, axis=0) / state1_laps.shape[0]
                state2_sw[i] = np.sum(state2_laps, axis=0) / state2_laps.shape[0]
                state3_sw[i] = np.sum(state3_laps, axis=0) / state3_laps.shape[0]
                state_diff_1[i] = abs(state1_sw[i] - state2_sw[i])
                state_diff_2[i] = abs(state2_sw[i] - state3_sw[i])
                state_diff_3[i] = abs(state1_sw[i] - state3_sw[i])
        
        # Dynamically create switch-stay ratios for each goal
        sw_state_ratios = [(state_diff_1[:, goals[i]] + state_diff_3[:, goals[i]]) / 2 for i in range(n_goals)]
    
    else:
        # If laps_needed is something other than 2 or 3, return empty arrays
        sw_state_ratios = [np.array([]) for _ in range(n_goals)]
    
    # Calculate overall ratio
    sw_state_ratio = np.nanmean(sw_state_ratios, axis=0)
    
    # Return overall ratio plus individual ratios
    return sw_state_ratio, *sw_state_ratios

def plot_sw_state_ratio(sess_dataframe, ses_settings):
    goals, lm_ids = parse_stable_goal_ids(ses_settings)
    n_goals = len(goals)
    
    # Get results
    results = calc_sw_state_ratio(sess_dataframe, ses_settings)
    sw_state_ratio = results[0]
    sw_state_ratios_individual = results[1:]
    
    print(f'Average Switch-Stay Ratio: {np.nanmean(sw_state_ratio):.2f}')
    
    if n_goals == 3:
        colors = ['b', 'g', 'r']
        labels = ['A', 'B', 'C']
    elif n_goals == 4:
        colors = ['b', 'g', 'r', 'm']
        labels = ['A', 'B', 'C', 'D']
    else:
        colors = plt.cm.tab10(np.linspace(0, 1, n_goals))
        labels = [chr(65 + i) for i in range(n_goals)]  # A, B, C, D, E, ...
    
    plt.figure(figsize=(10, 4))
    plt.plot(sw_state_ratio, label='Average', color='k')
    
    # Plot switch-stay ratio per goal
    for i in range(n_goals):
        plt.plot(sw_state_ratios_individual[i], label=labels[i], color=colors[i])
    
    plt.hlines(np.nanmean(sw_state_ratio), 0, len(sw_state_ratio), colors='k', linestyles='dashed', label='Mean')
    plt.ylim(0, 1)
    plt.xlabel('Lap')
    plt.ylabel('Switch-Stay Ratio')
    plt.legend()
    plt.title('Switch-Stay Ratio per State/Lap')
    plt.show()

def estimate_release_events(sess_dataframe, ses_settings):
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']
    lm_gap = lm_size + trial['offsets'][0]

    tmp = sess_dataframe.reset_index(drop=False, inplace=False)
    release_subset = tmp[tmp['Events'].str.contains('release', na=False) & ~tmp['Events'].str.contains('odour0', na=False)][['Events', 'Position']]
    release_subset = release_subset.dropna(subset='Events', how='all')

    release_subset_pos = release_subset['Position'].to_numpy()

    # Step 1: Make empty df to store results
    df = pd.DataFrame(np.nan, index=range(1000), columns=["pos", "idx", "released_odour"])
    last_val = release_subset_pos[-1]
    # Fill positions from the bottom upwards
    # This because there are less drifts as sessions progress
    for i in range(len(df)):
        df.loc[len(df)-1 - i, "pos"] = last_val - lm_gap * i

    # Step 2: Find release from idx match (strongest crteria, but it works!)
    for i in reversed(df.index):
        pos_val = df.at[i, "pos"]
        if np.isnan(pos_val):
            continue  # skip rows where pos is NaN

        # find index of closest-position row in events_df
        idx_closest = (tmp["Position"] - pos_val).abs().idxmin()
        event_closest = tmp.loc[idx_closest, "Events"]
        pos_closest = tmp.loc[idx_closest, "Position"]

        # ONLY fill df if this event is a release event
        if isinstance(event_closest, str) and event_closest.startswith("release"):
            df.at[i, "idx"] = idx_closest
            df.at[i, "released_odour"] = extract_int(event_closest)
            df.at[i, "pos"] = pos_closest
        else:
            df.at[i, "idx"] = idx_closest # Only store possible candidates

    # Step 3: Clean df by removing neagtive pos rows
    last_negative_idx = df[df["pos"] < 0].index.max() -1 # keep the last one, just in case
    df = df.loc[last_negative_idx+1:].reset_index(drop=True)

    # Step 4: Find closest release events. If there are multiple release, use earliest
    for i in reversed(df.index):
        if ~np.isnan(df.at[i, "released_odour"]):
            continue # we have already identified odour
        else:
            closed_idx = int(df.at[i, "idx"])
            chosen_idx, _, odour, chosen_pos = find_closest_events(tmp, closed_idx, pos_window = lm_size /2, event_priority=["release"], choose = "earlist")
            if odour is not None:
                df.at[i, "idx"] = chosen_idx
                df.at[i, "released_odour"] = odour
                df.at[i, "pos"] = chosen_pos

    # Step 5: Find closest prepare and flush events.
    for i in reversed(df.index):
        if ~np.isnan(df.at[i, "released_odour"]):
            continue # we have already identified odour
        else:
            closed_idx = int(df.at[i, "idx"])
            chosen_idx, _, odour, chosen_pos = find_closest_events(tmp, closed_idx, pos_window = lm_size /2, event_priority=["prepare", "flush"], choose = "average")
            if odour is not None:
                df.at[i, "idx"] = chosen_idx
                df.at[i, "released_odour"] = odour
                df.at[i, "pos"] = chosen_pos

    # Step 6: Clean the output format
    result = []
    for i, row in df.iterrows():
        if pd.isna(row["released_odour"]):
            continue  # no odour released → skip
        idx = int(row["idx"])
        if i == 0 and np.isnan(row["released_odour"]):
            continue # this means nothing was released. We check this at Step 7
        # get timestamp from summary dataframe
        ts = tmp.loc[int(idx), "time"]

        entry = [ts, float(row["pos"]), int(idx), int(row["released_odour"])]
        result.append(entry)

    # Step 7: Add the first odour stimulus that VR ABCD forgot
    # sometimes the VR drops the first release event, check for that and add first element if needed
    first_release = extract_int(trial['landmarks'][0][0]['odour'])
    if first_release != result[0][3]:
        result = [[pd.NaT, 0, -1, first_release]] + result

    result_df = pd.DataFrame(result,
                              columns=["time", "Position", "Index", "Odour"]
                              ).set_index("time")

    return result_df

def find_closest_events(
    df: pd.DataFrame,
    idx: int,
    pos_window: float = 3.0,
    event_priority=["release", "prepare", "flush"],
    choose = 'earlist',
    verbose = False,
):
    """
    For each idx, find the nearest event based on Position.

    For each event type in priority:
        - Search in a zigzag pattern around the idx:
          row, row-1, row+1, row-2, row+2, ...
        - At each candidate row j:
            * Require |Position(j) - pos0| <= pos_window
            * Skip odour 0
        - Stop searching in a direction once Position falls outside pos_window
        - Each candidate row is saved into a list candidate_idx
    
    Final steps choose representative idx from candidate_idx based on: choose
    """
    events_col = df["Events"].astype("string")
    n_rows = len(df)
    pos0 = df.at[idx, "Position"]

    candidate_idx = []
    chosen_idx = None
    chosen_event = None
    odour = None
    chosen_pos = None

    for ev_type in event_priority:
        # ---------- Zigzag search around idx ----------
        offset = 0
        up_active = True
        down_active = True

        while up_active or down_active:
            # Check current / upward direction: idx - offset
            if up_active:
                j_up = idx - offset
                if j_up < 0:
                    up_active = False
                else:
                    if abs(df.at[j_up, "Position"] - pos0) > pos_window:
                        # we assume Position is monotonic, so further up is outside window
                        up_active = False
                    else:
                        ev = events_col.iat[j_up]
                        if ev is not None and not pd.isna(ev) and "odour0" not in ev:
                            if ev_type in ev:
                                candidate_idx.append(j_up)

            # Check downward direction only for offset > 0 to avoid double-checking idx
            if offset > 0 and down_active:
                j_down = idx + offset
                if j_down >= n_rows:
                    down_active = False
                else:
                    if abs(df.at[j_down, "Position"] - pos0) > pos_window:
                        # we assume Position is monotonic, so further down is outside window
                        down_active = False
                    else:
                        ev = events_col.iat[j_down]
                        if ev is not None and not pd.isna(ev) and "odour0" not in ev:
                            if ev_type in ev:
                                candidate_idx.append(j_down)

            offset += 1  # expand zigzag radius

    if len(candidate_idx) > 0:
        if choose == 'earlist':
            chosen_idx = min(candidate_idx)
            chosen_event = events_col.iat[chosen_idx]
            chosen_pos = df.at[chosen_idx, "Position"]
            odour = extract_int(chosen_event)
        elif choose == 'average':
            center_idx = candidate_idx[0]
            chosen_idx = int(np.average(candidate_idx))

            chosen_pos = df.at[chosen_idx, "Position"]
            odour = extract_int(events_col.iat[center_idx])
            chosen_event = 'Estimated release: odour' + str(odour)
        else:
            raise NotImplementedError

        if verbose:
            if chosen_event is None:
                raise ValueError(
                    f"No event of types {event_priority} found within ±{pos_window} "
                    f"for expected release event around idx: {idx}."
                )

    return chosen_idx, chosen_event, odour, chosen_pos

def sanity_check_parsing(sess_dataframe, ses_settings):
    lick_position, lick_times, reward_times, reward_positions, release_df = get_event_parsed(sess_dataframe, ses_settings)
    event_ids = release_df["Odour"].to_numpy(dtype=int)
    
    # load number of LMs from settings (default to 10 for backward compatibility)
    n_landmarks = ses_settings.get('n_landmarks', 10)
    
    n_ids = len(event_ids) - (len(event_ids) % n_landmarks)
    event_ids = event_ids[:n_ids]
    
    # reshape to have n_landmarks columns (one for each target)
    event_ids_reshaped = event_ids.reshape(-1, n_landmarks)
    
    plt.figure(figsize=(10, 4))
    plt.imshow(event_ids_reshaped, aspect='auto', cmap='viridis_r', interpolation='none')
    plt.clim(0, np.max(event_ids))
    plt.colorbar()
    plt.title(f'Released Odour IDs ({n_landmarks} landmarks)')
    plt.xlabel('Landmark Index')
    plt.ylabel('Lap')
    plt.show()

    return event_ids

def threshold_lick_speed(sess_dataframe, speed_threshold=0.3):

    treadmill_speed = sess_dataframe['Treadmill'].to_numpy()
    lick_events = sess_dataframe['Licks'].to_numpy()

    # Create a boolean mask where speed is below threshold
    low_speed_mask = treadmill_speed < speed_threshold

    # Apply the mask to lick events
    filtered_licks = lick_events * low_speed_mask

    # Update the session dataframe with filtered licks
    sess_dataframe['Licks'] = filtered_licks

    return sess_dataframe

def estimate_lm_events(sess_dataframe, ses_settings):

    lm_position = sess_dataframe['LM_Position'].values[sess_dataframe['LM_Count'].values >= 0]

    lm_time = sess_dataframe.index[sess_dataframe['LM_Count'].values >= 0]

    lm_odour = sess_dataframe['LM_Odour'].values[sess_dataframe['LM_Count'].values >= 0]
    lm_odour = [extract_int(odour) for odour in lm_odour]

    lm_index = sess_dataframe['Buffer'].values[sess_dataframe['LM_Count'].values >= 0]

    lm_df = pd.DataFrame({
        'time': lm_time,
        'Position': lm_position,
        'Index': lm_index,
        'Odour': lm_odour
    }).set_index('time')

    if lm_df['Position'].iloc[0] != 0 and not 'initialCorridorOffset' in ses_settings:
        # Add initial landmark at position 0 if not present
        initial_lm = pd.DataFrame({
            'time': [sess_dataframe.index[0]], #set the index to the first time point to make alignment work
            'Position': [0],
            'Index': [-1],
            'Odour': [0]  # Assume first odour is the initial one
        }).set_index('time')
        lm_df = pd.concat([initial_lm, lm_df]).reset_index().set_index('time')
        sess_dataframe.loc[sess_dataframe.index[0], 'LM_Position'] = 0 #amend sess_dataframe with the first position, otherwise alignment fails
        sess_dataframe.loc[sess_dataframe.index[0], 'LM_Count'] = -1
        
    return lm_df,sess_dataframe

def load_analog_data(base_path, ses_rig_settings):
    channel_names = []
    for c in ses_rig_settings['analogInputChannels']:
        channel_names.append(c['alias'])
    print(f"Analog channels found: {channel_names}")
    analog_reader = AnalogData("behav/analog-data/*", channel_names, len(channel_names))
    analog_data = aeon.load(Path(base_path), analog_reader)
    analog_data = analog_data.reset_index() # aeon load assumes our indices are valid harp timestamps which they are not in this case
    analog_data = analog_data.drop(columns='time')

    return analog_data

def align_analog_to_events(analog_data, sess_dataframe):

    buffer_data = sess_dataframe[['Buffer']].dropna().drop_duplicates()
    buffer_size = int(analog_data.shape[0] / buffer_data.shape[0]) # how many samples per buffer did we record?

    buffer_seconds = (buffer_data.index - datetime.datetime(1904, 1, 1)).total_seconds()
    sliced_index = np.array(analog_data.index)[(buffer_size-1)::buffer_size]


    o_m, o_b = np.polyfit(sliced_index, buffer_seconds, 1)
    index_to_timestamp = lambda x: x*o_m + o_b

    remapped_analog_index = aeon.aeon(index_to_timestamp(analog_data["rewards"].index))
    remapped_analog_data = analog_data
    remapped_analog_data = remapped_analog_data.set_index(remapped_analog_index)

    return remapped_analog_data
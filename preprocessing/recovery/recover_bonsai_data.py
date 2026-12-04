"""Recover a frozen-clock Bonsai session into a loadable session directory.

The original session is never modified. By default the recovered session is
written to ``<original session>/recovered_bonsai`` with the usual
``behav/<stream>`` layout. Recovered CSV files retain their original columns
and filenames, but their ``Seconds`` columns contain reconstructed times.

The analog acquisition cannot be recovered. The output therefore contains an
empty ``behav/analog-data`` directory with an explanatory README instead of
copying the truncated analog files. This is important: copying the truncated
analog CSV would make normal loaders crop the reconstructed session back to
the first second.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# When this file is executed directly, Python adds preprocessing/recovery to
# sys.path rather than the repository root. Add the root so package imports
# behave the same as they do under ``python -m``.
if __package__ in (None, ""):
    repository_root = Path(__file__).resolve().parents[2]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

import preprocessing.parse_bonsai_functions as pbf
import preprocessing.recovery.parse_bonsai_recovery as recovery


AEON_EPOCH = pd.Timestamp("1904-01-01")
DEFAULT_OUTPUT_NAME = "recovered_bonsai"


def _real_files(directory: Path, pattern: str = "*") -> list[Path]:
    """Return non-AppleDouble files in deterministic order."""
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.is_file() and not path.name.startswith("._")
    )


def _one_csv(behav: Path, stream: str) -> Path:
    files = _real_files(behav / stream, "*.csv")
    if not files:
        raise FileNotFoundError(f"No CSV found for required stream {stream!r} in {behav}")
    if len(files) > 1:
        raise ValueError(
            f"Expected one CSV for stream {stream!r}, found {len(files)}: "
            + ", ".join(path.name for path in files)
        )
    return files[0]


def _seconds(index: pd.Index) -> np.ndarray:
    """Convert an Aeon datetime index back to seconds since 1904-01-01."""
    return (pd.DatetimeIndex(index) - AEON_EPOCH).total_seconds().to_numpy()


def _write_stream(frame: pd.DataFrame, source: Path, output_behav: Path, stream: str) -> Path:
    if "Seconds" not in frame.columns:
        raise ValueError(f"{source} has no Seconds column")
    destination = output_behav / stream / source.name
    destination.parent.mkdir(parents=True, exist_ok=False)
    frame.to_csv(destination, index=False)
    return destination


def _replace_seconds(frame: pd.DataFrame, times: np.ndarray, stream: str) -> pd.DataFrame:
    if len(frame) != len(times):
        raise ValueError(
            f"Recovered {stream} timestamp count ({len(times)}) does not match "
            f"the source row count ({len(frame)})"
        )
    result = frame.copy()
    result["Seconds"] = np.asarray(times, dtype=float)
    return result


def _landmark_rows_and_times(
    behav: Path,
    position_times: np.ndarray,
    position_values: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Select and time landmark rows exactly as load_data_frozen_clock does."""
    source = _one_csv(behav, "current-landmark")
    original = pd.read_csv(source)
    canonical = recovery._read(behav, "current-landmark", recovery.LM_COLUMNS)
    if canonical is None:
        raise FileNotFoundError(f"No current-landmark CSV found in {behav}")
    if canonical["Odour"].dtype != object:
        canonical = recovery._read(behav, "current-landmark", recovery.LM_COLUMNS_OLD)

    selected = canonical[canonical["Visited"] == False].drop_duplicates(  # noqa: E712
        subset=["Position"], keep="first"
    )
    source_rows = selected.index.to_numpy()
    entry_positions = selected["Position"].to_numpy() - selected["Size"].to_numpy() / 2
    indices = np.searchsorted(
        np.maximum.accumulate(position_values), entry_positions, side="left"
    )
    reached = indices < len(position_times)
    source_rows = source_rows[reached]
    times = recovery._strictly_increasing(position_times[indices[reached]])
    return original.iloc[source_rows].reset_index(drop=True), times


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _copy_settings(source_behav: Path, output_behav: Path) -> None:
    for stream in ("session-settings", "rig-settings"):
        sources = _real_files(source_behav / stream)
        if not sources:
            raise FileNotFoundError(f"No files found in {source_behav / stream}")
        destination = output_behav / stream
        destination.mkdir(parents=True, exist_ok=False)
        for source in sources:
            shutil.copy2(source, destination / source.name)


def _write_camera_stream(
    source_behav: Path,
    output_behav: Path,
    stream: str,
    t0: float,
    duration_s: float,
    link_videos: bool,
) -> None:
    directory = source_behav / stream
    csv_files = _real_files(directory, "*.csv")
    media_files = [path for path in _real_files(directory) if path.suffix.lower() != ".csv"]
    if not csv_files and not media_files:
        return
    if len(csv_files) > 1:
        raise ValueError(f"Expected at most one camera CSV in {directory}, found {len(csv_files)}")

    destination = output_behav / stream
    destination.mkdir(parents=True, exist_ok=False)
    if csv_files:
        source = csv_files[0]
        frame = pd.read_csv(source)
        times = recovery._uniform_times(len(frame), t0, duration_s)
        _replace_seconds(frame, times, stream).to_csv(destination / source.name, index=False)

    if link_videos:
        for source in media_files:
            target = destination / source.name
            target.symlink_to(os.path.relpath(source, start=destination))


def export_recovered_session(
    session: Path | str,
    output: Path | str | None = None,
    *,
    duration_s: float | None = None,
    link_videos: bool = True,
) -> Path:
    """Recover ``session`` and export it using the normal Bonsai directory layout.

    The destination must not already exist. Files are first written to a
    temporary sibling directory and moved into place only after validation.
    """
    session = Path(session).expanduser().resolve()
    if not session.is_dir():
        raise NotADirectoryError(session)
    source_behav = session / "behav"
    if not source_behav.is_dir():
        raise NotADirectoryError(source_behav)

    output = Path(output).expanduser() if output is not None else session / DEFAULT_OUTPUT_NAME
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.resolve()
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Choose a different --output path or remove it explicitly."
        )

    session_settings, _ = pbf.load_settings(session)
    recovered = recovery.load_data_frozen_clock(
        session, session_settings, duration_s=duration_s
    )
    reconstruction = recovered.attrs["reconstruction"]
    duration = float(reconstruction["duration_s"])

    position_source = _one_csv(source_behav, "current-position")
    position = pd.read_csv(position_source)
    treadmill_source = _one_csv(source_behav, "treadmill-speed")
    treadmill = pd.read_csv(treadmill_source)
    licks_source = _one_csv(source_behav, "licks")
    licks = pd.read_csv(licks_source)
    events_source = _one_csv(source_behav, "experiment-events")
    events = pd.read_csv(events_source)
    rewards_source = _one_csv(source_behav, "reward")
    rewards = pd.read_csv(rewards_source)

    t0 = float(min(position["Seconds"].min(), treadmill["Seconds"].min(), licks["Seconds"].min()))
    position_times = recovery._uniform_times(len(position), t0, duration)
    treadmill_times = recovery._uniform_times(len(treadmill), t0, duration)
    lick_times = recovery._uniform_times(len(licks), t0, duration)
    event_times = _seconds(recovered["Events"].dropna().index)
    reward_times = _seconds(recovered["Rewards"].dropna().index)

    rewards = rewards[rewards["Value"] != "ManualReward"].reset_index(drop=True)

    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=parent))
    output_behav = temporary / "behav"
    output_behav.mkdir()

    try:
        _copy_settings(source_behav, output_behav)
        _write_stream(
            _replace_seconds(position, position_times, "current-position"),
            position_source,
            output_behav,
            "current-position",
        )
        _write_stream(
            _replace_seconds(treadmill, treadmill_times, "treadmill-speed"),
            treadmill_source,
            output_behav,
            "treadmill-speed",
        )
        _write_stream(
            _replace_seconds(licks, lick_times, "licks"),
            licks_source,
            output_behav,
            "licks",
        )
        _write_stream(
            _replace_seconds(events, event_times, "experiment-events"),
            events_source,
            output_behav,
            "experiment-events",
        )
        _write_stream(
            _replace_seconds(rewards, reward_times, "reward"),
            rewards_source,
            output_behav,
            "reward",
        )

        landmark_dir = source_behav / "current-landmark"
        if landmark_dir.is_dir():
            landmark_source = _one_csv(source_behav, "current-landmark")
            landmarks, landmark_times = _landmark_rows_and_times(
                source_behav,
                position_times,
                position["Value.Length"].to_numpy(),
            )
            _write_stream(
                _replace_seconds(landmarks, landmark_times, "current-landmark"),
                landmark_source,
                output_behav,
                "current-landmark",
            )

        for camera in ("camera-face", "camera-pupil"):
            _write_camera_stream(
                source_behav,
                output_behav,
                camera,
                t0,
                duration,
                link_videos,
            )

        analog_dir = output_behav / "analog-data"
        analog_dir.mkdir()
        (analog_dir / "RECOVERY_NOT_AVAILABLE.txt").write_text(
            "The original NIDAQ analog acquisition stopped and cannot be reconstructed.\n"
            "The truncated analog CSV/BIN files are intentionally not copied because they would\n"
            "cause normal session loaders to crop the recovered behavioural data.\n"
            "This session cannot be aligned to imaging via analog barcode or photodiode data.\n",
            encoding="utf-8",
        )

        metadata = {
            "source_session": str(session),
            "output_session": str(output),
            "data_quality": recovered.attrs["data_quality"],
            "reconstruction": reconstruction,
            "camera_media": "relative symlinks to original files" if link_videos else "not included",
            "analog_data": "not recoverable; truncated original intentionally omitted",
        }
        (temporary / "recovery_metadata.json").write_text(
            json.dumps(metadata, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )

        loaded = pbf.load_data(temporary)
        if len(loaded) == 0:
            raise ValueError("Standard loader returned an empty recovered session")
        if int(loaded["Rewards"].notna().sum()) != len(rewards):
            raise ValueError("Recovered reward count changed during export validation")

        temporary.rename(output)
    except Exception:
        print(f"Recovery export failed; partial output retained for inspection at {temporary}")
        raise

    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recover a frozen-clock Bonsai session into a normal session folder."
    )
    parser.add_argument("session", type=Path, help="Original session directory containing behav/")
    parser.add_argument(
        "--output",
        type=Path,
        help=f"Destination session directory (default: SESSION/{DEFAULT_OUTPUT_NAME})",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        help="Override the camera-derived session duration in seconds",
    )
    parser.add_argument(
        "--no-video-links",
        action="store_true",
        help="Do not add relative symlinks to the original camera video files",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    output = export_recovered_session(
        args.session,
        args.output,
        duration_s=args.duration_s,
        link_videos=not args.no_video_links,
    )
    print(f"Recovered session written to: {output}")


if __name__ == "__main__":
    main()


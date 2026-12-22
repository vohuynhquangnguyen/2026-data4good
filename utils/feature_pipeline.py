"""Model input matrix for the three-model ensemble.

Role in the pipeline
--------------------
``build_matrix`` is the entry point. training_functions.py calls it for every tuning,
validation and final fit, and the notebook's inference cell calls it to build the test
inputs. It returns one row per call (training and test calls together, in the order
received) holding the columns that the saved model recipes in config/ ask for.

How the matrix is built
-----------------------
1. Read train.csv and test.csv and add bookkeeping columns (``load_calls``).
2. Add label-free features computed from the calls alone (``with_label_free_features``):
   clock, case-type code parts, category codes, an intersection key, entry delay, the
   history of calls at the same place / grid / type, and the previous incident by number.
3. Join the prepared files in prepared/: the notebook's features.pkl (keyword flags,
   call counts, calendar and landmark columns), context_sources.py's features.csv.gz
   (map distances, airport weather, interactions) and the notebook's
   public_context_features.npz (crash, EMS, tree and park data by census tract).
4. Derive tract-level crash and EMS exposure, interactions with call groups, and
   repeat-call and activity features.
5. Split the rows into fit and validation rows for the requested fold, then add the
   label-based features, computed from the fit rows' priorities only.

Priorities enter only in step 5, and only from fit rows. The place/type history counts
also leave out each training call's own calendar quarter (``_out_of_quarter_counts``).
The trained models depend on these column names and values: changing a formula or a
constant changes the features and needs retraining.
"""
from __future__ import annotations

import argparse   # unused; kept from the original script
import gc         # unused; kept from the original script
import hashlib
import itertools  # unused; kept from the original script
import json
import os
import time as clock
from datetime import datetime  # unused; kept from the original script
from pathlib import Path
import numpy as np
import pandas as pd

# CPU threads available on a SLURM cluster node (8 elsewhere). Not used in this module.
THREADS = int(os.getenv('SLURM_CPUS_PER_TASK', '8'))


# =============================================================================
# File helpers (not used by build_matrix; kept for scripts that import them)
# =============================================================================
def read(path):
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    """Write JSON through a temporary file, so readers never see a half-written file.

    On Windows the final rename can fail while another process has the file open, so it
    is retried with growing pauses (0.1 s to 1.6 s) before giving up.
    """
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 5:
                raise
            clock.sleep(.1 * 2**attempt)


def digest(path):
    """SHA-256 of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# =============================================================================
# Call data settings
# =============================================================================
# Feature snapshot for the original 2022-24 fit, with the original column order.
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
PRIORITY_LABELS = np.array([1, 2, 3, 4, 5, 6, 9])  # class index i <-> priority PRIORITY_LABELS[i]
N_CLASSES = len(PRIORITY_LABELS)
P1_INDEX = 0
UNLABELLED = -1   # class index of test calls
NO_GROUP = -1     # group id of a call with a missing grouping value
ID_COLUMN = "PrimaryKey"
TARGET_COLUMN = "Priority"

# PrimaryKey looks like "PD2022123456": characters 2-5 are the year, the rest a running number.
INCIDENT_YEAR_DIGITS = slice(2, 6)
INCIDENT_COUNTER_DIGITS = slice(6, None)

LOCAL_TIMEZONE = "America/Phoenix"            # Arizona: UTC-7 all year, no daylight saving
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S+00"     # OccurrenceDatetime is published in UTC
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 1440
QUARTERS_PER_YEAR = 4

# Start of the current dispatch regime. Not used: build_matrix computes the rows after
# this date (see _split) but fits the label-based features on all fit rows.
CURRENT_REGIME_START = pd.Timestamp("2022-06-06")

TEXT_COLUMNS = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup", "HowReceived",
    "Zone", "Grid", "ReportBeat", "ReportDistrict", "CharacterArea",
]
CODED_COLUMNS = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "code_suffix", "code_family", "HowReceived",
]
MISSING_CATEGORY = "<NA>"
LETTER_CODE_SUFFIX = "ALPHA"                       # suffix given to codes that start with a letter
CHANNELS = {"911": "9", "officer": "S", "phone": "T"}  # HowReceived codes

TIME_ORDER = ["local_time", "incident_year", "incident_counter"]
CREATION_ORDER = ["incident_year", "incident_counter"]

COORDINATE_DECIMALS = 5
HISTORY_WINDOWS_MINUTES = {"1h": 60, "6h": 360, "24h": 1440, "7d": 10080}
CITY_WINDOWS_MINUTES = {"1h": 60, "6h": 360}
EMERGENCY_TYPE_MIN_P1_SHARE = 0.5  # a case type counts as "emergency" if over half its calls are P1

# Smoothing strength: shares are pulled toward a prior as if this many extra calls had
# the prior's mix, so a type or place seen only a few times does not get extreme shares.
CASE_TYPE_PSEUDO_ROWS = 20.0
PLACE_TYPE_PSEUDO_ROWS = 5.0


# =============================================================================
# 1. Calls
# =============================================================================
def load_calls(data_dir: Path) -> pd.DataFrame:
    """All calls, labelled and unlabelled, in the order they were received."""
    raw = pd.concat([_read_calls(data_dir / TRAIN_FILE), _read_calls(data_dir / TEST_FILE)], ignore_index=True)
    calls = raw.join(_bookkeeping_columns(raw))
    return calls.sort_values(TIME_ORDER).reset_index(drop=True)


def _read_calls(path: Path) -> pd.DataFrame:
    """Codes arrive padded with spaces ('239F  '), so every text column is stripped."""
    text_columns = TEXT_COLUMNS + [ID_COLUMN]
    calls = pd.read_csv(path, dtype={column: "string" for column in text_columns})
    stripped = {column: calls[column].str.strip() for column in text_columns}
    return calls.assign(**stripped)


def _bookkeeping_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Label flag and class index, local time, and the year and running number from PrimaryKey."""
    priority = raw[TARGET_COLUMN]
    utc_time = pd.to_datetime(raw["OccurrenceDatetime"], format=TIMESTAMP_FORMAT, utc=True)
    return pd.DataFrame({
        "is_labelled": priority.notna(),
        "target": _class_index(priority),
        "local_time": utc_time.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None),
        "incident_year": raw[ID_COLUMN].str[INCIDENT_YEAR_DIGITS].astype(int),
        "incident_counter": raw[ID_COLUMN].str[INCIDENT_COUNTER_DIGITS].astype(int),
    })


def _class_index(priority: pd.Series) -> pd.Series:
    """Position of each priority in PRIORITY_LABELS; UNLABELLED for calls without a priority."""
    index_by_label = {label: index for index, label in enumerate(PRIORITY_LABELS)}
    return priority.map(index_by_label).fillna(UNLABELLED).astype(int)


# =============================================================================
# 2. Label-free features
# =============================================================================
def clock_features(calls: pd.DataFrame) -> pd.DataFrame:
    """Local hour, minute of the day, weekday (Monday = 0) and minute of the week."""
    local_time = calls["local_time"]
    minute_of_day = local_time.dt.hour * MINUTES_PER_HOUR + local_time.dt.minute
    day_of_week = local_time.dt.day_of_week
    return pd.DataFrame({
        "hour": local_time.dt.hour,
        "minute_of_day": minute_of_day,
        "day_of_week": day_of_week,
        "minute_of_week": day_of_week * MINUTES_PER_DAY + minute_of_day,
    })


def case_type_parts(calls: pd.DataFrame) -> pd.DataFrame:
    """Split codes such as '487R' into the offence number (487) and the modifier (R = report)."""
    code = calls["InitialCaseType"].fillna("")
    number = code.str.extract(r"^(\d+)", expand=False)
    modifier = code.str.replace(r"^\d+", "", regex=True)
    return pd.DataFrame({
        "code_number": pd.to_numeric(number, errors="coerce"),
        "code_suffix": modifier.where(number.notna(), LETTER_CODE_SUFFIX),
        "code_family": number.fillna(code),
    })


def category_codes(calls: pd.DataFrame) -> pd.DataFrame:
    """One integer code per category value; missing values get a code of their own."""
    codes = {f"{column}_code": _codes(calls[column]) for column in CODED_COLUMNS}
    return pd.DataFrame(codes, index=calls.index)


def _codes(values: pd.Series) -> np.ndarray:
    """Integer codes in sorted order of the values, with MISSING_CATEGORY for missing ones."""
    return pd.Categorical(values.astype("string").fillna(MISSING_CATEGORY)).codes


def place_column(calls: pd.DataFrame) -> pd.DataFrame:
    """Coordinates are published snapped to the nearest intersection, so equal coordinates mean 'same place'."""
    latitude = calls["Latitude"].round(COORDINATE_DECIMALS).astype(str)
    longitude = calls["Longitude"].round(COORDINATE_DECIMALS).astype(str)
    place = (latitude + "," + longitude).where(calls["Latitude"].notna())
    return pd.DataFrame({"place": place})


def entry_delay_features(calls: pd.DataFrame) -> pd.DataFrame:
    """How late each call was entered, judged by its incident number.

    Incident numbers are handed out as calls are created, so in number order the
    occurrence times normally rise. ``behind_frontier_min`` is how many minutes this
    call's occurrence time lies behind the latest occurrence time among calls numbered
    before it in the same year: large values suggest a call entered after the event,
    such as a report. Also: minutes since the previous incident's occurrence, and the
    jump in incident number from it.
    """
    in_creation_order = calls.sort_values(CREATION_ORDER)
    year = in_creation_order["incident_year"]
    time = in_creation_order["local_time"]
    latest_time_seen_before = time.groupby(year).cummax().groupby(year).shift(1)
    features = pd.DataFrame({
        "behind_frontier_min": _minutes(latest_time_seen_before - time),
        "since_previous_incident_min": _minutes(time - time.groupby(year).shift(1)),
        "incident_number_gap": in_creation_order["incident_counter"].groupby(year).diff(),
    })
    return features.reindex(calls.index)


def _minutes(duration: pd.Series) -> pd.Series:
    return duration.dt.total_seconds() / SECONDS_PER_MINUTE


def place_history_features(calls: pd.DataFrame) -> pd.DataFrame:
    """Earlier calls at the same place, place and type, or grid and type. Requires rows in time order."""
    parts = [
        _previous_call_features(calls, ["place"], "place"),
        _previous_call_features(calls, ["place", "InitialCaseType_code"], "place_type"),
        _previous_call_features(calls, ["Grid", "InitialCaseType_code"], "grid_type"),
        _previous_call_types(calls),
        _gaps_since_channel_calls(calls),
        _recent_call_counts(calls),
    ]
    return pd.concat(parts, axis=1)


def _previous_call_features(calls: pd.DataFrame, group_columns: list[str], prefix: str) -> pd.DataFrame:
    """Gap to the previous call in the group, and that call's channel and entry delay."""
    grouped = calls.groupby(group_columns, dropna=True, sort=False)
    return pd.DataFrame({
        f"{prefix}_gap_min": _minutes(grouped["local_time"].diff()),
        f"{prefix}_prev_channel_code": grouped["HowReceived_code"].shift(1),
        f"{prefix}_prev_entry_delay_min": grouped["behind_frontier_min"].shift(1),
    })


def _previous_call_types(calls: pd.DataFrame) -> pd.DataFrame:
    """The types of the two previous calls at the place, and how long ago the earlier of them was."""
    by_place = calls.groupby("place", sort=False)
    current_type = calls["InitialCaseType_code"]
    previous_type = by_place["InitialCaseType_code"].shift(1)
    second_previous_type = by_place["InitialCaseType_code"].shift(2)
    return pd.DataFrame({
        "place_prev_type_code": previous_type,
        "place_prev_same_type": _equal_where_known(previous_type, current_type),
        "place_gap2_min": _minutes(calls["local_time"] - by_place["local_time"].shift(2)),
        "place_prev2_same_type": _equal_where_known(second_previous_type, current_type),
        "place_total_calls_before": by_place.cumcount().where(calls["place"].notna()),
    })


def _equal_where_known(earlier: pd.Series, current: pd.Series) -> pd.Series:
    """1.0 / 0.0 for equal / different; missing where there is no earlier call."""
    return (earlier == current).astype(float).where(earlier.notna())


def _gaps_since_channel_calls(calls: pd.DataFrame) -> pd.DataFrame:
    """Minutes since the last earlier 911, officer-initiated and phone call at the same place."""
    gaps = {
        f"place_gap_since_{name}_min": _gap_since_last_matching(calls, calls["HowReceived"] == code)
        for name, code in CHANNELS.items()
    }
    return pd.DataFrame(gaps)


def _gap_since_last_matching(calls: pd.DataFrame, matches: pd.Series) -> pd.Series:
    """Minutes since the most recent earlier call at the same place for which `matches` is true."""
    matching_time = calls["local_time"].where(matches)
    earlier_match = matching_time.groupby(calls["place"]).shift(1)
    last_match = earlier_match.groupby(calls["place"]).ffill()
    return _minutes(calls["local_time"] - last_match)


def _recent_call_counts(calls: pd.DataFrame) -> pd.DataFrame:
    """Earlier calls in trailing windows: per place, place and type, grid and type, grid, and city-wide."""
    seconds = _seconds_since_first_call(calls)
    groups = {
        "place": _group_ids(calls, ["place"]),
        "place_type": _group_ids(calls, ["place", "InitialCaseType_code"]),
        "grid_type": _group_ids(calls, ["Grid", "InitialCaseType_code"]),
        "grid": _group_ids(calls, ["Grid"]),
    }
    counts = {
        f"{prefix}_n_{window}": _earlier_calls_in_window(group_ids, seconds, minutes)
        for prefix, group_ids in groups.items()
        for window, minutes in HISTORY_WINDOWS_MINUTES.items()
    }
    whole_city = np.zeros(len(calls), dtype=np.int64)
    for window, minutes in CITY_WINDOWS_MINUTES.items():
        counts[f"city_n_{window}"] = _earlier_calls_in_window(whole_city, seconds, minutes)
    return pd.DataFrame(counts, index=calls.index)


def _seconds_since_first_call(calls: pd.DataFrame) -> np.ndarray:
    elapsed = calls["local_time"] - calls["local_time"].min()
    return elapsed.dt.total_seconds().to_numpy().astype(np.int64)


def _group_ids(calls: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Integer id per group; NO_GROUP where any grouping column is missing."""
    ids = calls.groupby(columns, dropna=True, sort=False).ngroup()
    return ids.fillna(NO_GROUP).astype(np.int64).to_numpy()


def _earlier_calls_in_window(group_ids: np.ndarray, seconds: np.ndarray, window_minutes: int) -> np.ndarray:
    """For each call, how many earlier calls of its group fall inside the trailing window.

    Rows must be in time order. Group and time are packed into one sortable number so that a single
    binary search finds the start of each call's window inside its own group.
    """
    window_seconds = window_minutes * SECONDS_PER_MINUTE
    group_spacing = int(seconds.max()) + window_seconds + 1
    known = group_ids != NO_GROUP
    packed = group_ids[known] * group_spacing + seconds[known]
    order = np.argsort(packed, kind="stable")
    rank = np.empty(len(packed), dtype=np.int64)
    rank[order] = np.arange(len(packed))
    window_start_rank = np.searchsorted(packed[order], packed - window_seconds, side="left")
    counts = np.full(len(group_ids), np.nan)
    counts[known] = rank - window_start_rank
    return counts


def previous_incident_features(calls: pd.DataFrame) -> pd.DataFrame:
    """Compare each call with the previous incident by number in the same year."""
    in_creation_order = calls.sort_values(CREATION_ORDER)
    compared = ["place", "Grid", "InitialCaseType_code", "HowReceived_code"]
    previous = in_creation_order.groupby("incident_year", sort=False)[compared].shift(1)
    features = pd.DataFrame({
        "prev_incident_same_place": _equal_where_known(previous["place"], in_creation_order["place"]),
        "prev_incident_same_grid": _equal_where_known(previous["Grid"], in_creation_order["Grid"]),
        "prev_incident_same_type": _equal_where_known(previous["InitialCaseType_code"], in_creation_order["InitialCaseType_code"]),
        "prev_incident_type_code": previous["InitialCaseType_code"],
        "prev_incident_channel_code": previous["HowReceived_code"],
    })
    return features.reindex(calls.index)


LABEL_FREE_STEPS = (
    clock_features, case_type_parts, category_codes, place_column,
    entry_delay_features, place_history_features, previous_incident_features,
)


def with_label_free_features(calls: pd.DataFrame) -> pd.DataFrame:
    """Each step may use the columns added by the steps before it."""
    for build_columns in LABEL_FREE_STEPS:
        calls = calls.join(build_columns(calls))
    return calls


# =============================================================================
# 3. Label-based features (priorities of fit rows only)
# =============================================================================
def with_label_based_features(calls: pd.DataFrame, fit_rows: np.ndarray) -> pd.DataFrame:
    return calls.join(label_based_features(calls, fit_rows))


def label_based_features(calls: pd.DataFrame, fit_rows: np.ndarray) -> pd.DataFrame:
    """Priority-share features computed from the labels of `fit_rows` only.

    - type_p*: smoothed priority mix of the call's own case type;
    - place_prev_p*: the same for the previous call's type at this place (its priority
      itself is unknown at call time, so its type's usual mix stands in for it);
    - prev_incident_p1: P1 share of the previous incident's type;
    - place_gap_since_emergency_min: minutes since the last earlier call at the place
      whose type is mostly P1;
    - place_type_history_*: priority mix of earlier fit calls with this place and type.
    """
    shares_by_type = _shares_by_case_type(calls, fit_rows)
    own_type_shares = shares_by_type[calls["InitialCaseType_code"].to_numpy()]
    is_emergency_type = pd.Series(own_type_shares[:, P1_INDEX] > EMERGENCY_TYPE_MIN_P1_SHARE, index=calls.index)
    gap_since_emergency = _gap_since_last_matching(calls, is_emergency_type)
    parts = [
        _share_columns("type", own_type_shares, calls.index),
        _share_columns("place_prev", _shares_of(calls["place_prev_type_code"], shares_by_type), calls.index),
        pd.DataFrame({
            "prev_incident_p1": _shares_of(calls["prev_incident_type_code"], shares_by_type)[:, P1_INDEX],
            "place_gap_since_emergency_min": gap_since_emergency,
        }),
        _place_type_history(calls, fit_rows, own_type_shares),
    ]
    return pd.concat(parts, axis=1)


def class_shares(target: np.ndarray) -> np.ndarray:
    """Share of each priority among the given class indexes."""
    counts = np.bincount(target, minlength=N_CLASSES).astype(float)
    return counts / counts.sum()


def _shares_by_case_type(calls: pd.DataFrame, fit_rows: np.ndarray) -> np.ndarray:
    """One row of smoothed priority shares per case-type code."""
    type_ids = calls["InitialCaseType_code"].to_numpy().astype(np.int64)
    target = calls["target"].to_numpy()
    counts = _class_counts(type_ids[fit_rows], target[fit_rows], int(type_ids.max()) + 1)
    return _smoothed_shares(counts, class_shares(target[fit_rows]), CASE_TYPE_PSEUDO_ROWS)


def _shares_of(type_codes: pd.Series, shares_by_type: np.ndarray) -> np.ndarray:
    """Usual priority mix of each given case type: a stand-in for an earlier call's unknown priority."""
    known = type_codes.notna().to_numpy()
    shares = np.full((len(type_codes), N_CLASSES), np.nan)
    shares[known] = shares_by_type[type_codes[known].astype(int).to_numpy()]
    return shares


def _place_type_history(calls: pd.DataFrame, fit_rows: np.ndarray, prior_shares: np.ndarray) -> pd.DataFrame:
    """Priority mix of fit calls with the same place and type, smoothed toward the type's mix."""
    group_ids = _group_ids(calls, ["place", "InitialCaseType_code"])
    counts = _out_of_quarter_counts(group_ids, calls["target"].to_numpy(), _calendar_quarter(calls), fit_rows)
    shares = _smoothed_shares(counts, prior_shares, PLACE_TYPE_PSEUDO_ROWS)
    history = _share_columns("place_type_history", shares, calls.index)
    return history.assign(place_type_history_n=counts.sum(axis=1))


def _calendar_quarter(calls: pd.DataFrame) -> np.ndarray:
    local_time = calls["local_time"]
    return (local_time.dt.year * QUARTERS_PER_YEAR + local_time.dt.quarter).to_numpy()


def _out_of_quarter_counts(group_ids: np.ndarray, target: np.ndarray, quarter: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Per call, class counts among fit rows of its group, leaving out the call's own calendar quarter.

    Calls outside the fitting period (validation and test calls) get the counts of all fit rows.
    Calls without a group get missing counts.
    """
    n_groups = int(group_ids.max()) + 1
    fit_with_group = fit_rows[group_ids[fit_rows] != NO_GROUP]
    all_counts = _class_counts(group_ids[fit_with_group], target[fit_with_group], n_groups)
    has_group = group_ids != NO_GROUP
    counts = np.full((len(group_ids), N_CLASSES), np.nan)
    counts[has_group] = all_counts[group_ids[has_group]]
    for one_quarter in np.unique(quarter[fit_with_group]):
        rows = fit_with_group[quarter[fit_with_group] == one_quarter]
        own_quarter_counts = _class_counts(group_ids[rows], target[rows], n_groups)
        counts[rows] = all_counts[group_ids[rows]] - own_quarter_counts[group_ids[rows]]
    return counts


def _class_counts(group_ids: np.ndarray, target: np.ndarray, n_groups: int) -> np.ndarray:
    """Matrix [group, class] of how many rows of each group have each class."""
    counts = np.zeros((n_groups, N_CLASSES))
    np.add.at(counts, (group_ids, target), 1.0)
    return counts


def _smoothed_shares(counts: np.ndarray, prior_shares: np.ndarray, pseudo_rows: float) -> np.ndarray:
    """(counts + pseudo_rows * prior) / (total + pseudo_rows): the prior wins when counts are few."""
    total = counts.sum(axis=1, keepdims=True)
    return (counts + pseudo_rows * prior_shares) / (total + pseudo_rows)


def _share_columns(prefix: str, shares: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Columns <prefix>_p1 ... <prefix>_p9, one per priority."""
    names = [f"{prefix}_p{label}" for label in PRIORITY_LABELS]
    return pd.DataFrame(shares, columns=names, index=index)


CATEGORICAL_FEATURES = [f"{column}_code" for column in CODED_COLUMNS]
CALL_FEATURES = CATEGORICAL_FEATURES + ["code_number", "hour", "minute_of_day", "day_of_week", "minute_of_week"]


# =============================================================================
# Model matrix settings (build_matrix)
# =============================================================================
FIRST_YEAR = 2022       # earliest calls in train.csv
LAST_TRAIN_YEAR = 2024  # validation folds 1-4 are this year's quarters
TEST_YEAR = 2025        # every test.csv call, all unlabelled
FINAL_FOLD = 5          # fit on every labelled call and predict the test calls

# Columns taken from the notebook's prepared/features.pkl:
# its own call-history and keyword columns, joined with a "legacy_" prefix ...
LEGACY_FEATURES = r'^(kw_|ct_suffixR$|ct_is_alpha$|n_(city|zone|type|typezone|typegrid|grid|ll|lltype)_|s_prev_|has_ll$|weekend$|doy$)'
# ... and its calendar, landmark-distance and hourly temperature columns.
NOTEBOOK_CONTEXT = r'^(wx_temperature_2m|is_holiday|asu_in_session|asu_home_game_day|svi_|km_|game_|session_|late_)'

# Crash and EMS records (public_context_features.npz) are dated in days since DAY_ZERO.
DAY_ZERO = pd.Timestamp('2010-01-01')
# Only records dated at least EVENT_LAG_DAYS before the call are counted.
EVENT_LAG_DAYS = 31
CRASH_WINDOWS_DAYS = (90, 365)
CRASH_RATE_WINDOW_DAYS = 365
EMS_WINDOWS_DAYS = (30, 90, 365)
CITY_EMS_WINDOW_DAYS = 30
MIN_LAND_KM2 = .001     # keeps tree density finite for a tract with almost no land
HEAT_START_C = 35       # tree_heat counts degrees above this temperature

# Columns computed from the call's coordinates. They are blanked when the call has no
# coordinates or lies outside the Tempe area, where they would be meaningless.
LOCATION_PREFIXES = ('km_', 'game_', 'session_', 'late_', 'map_')
LOCATION_CTX = ('road', 'ramp', 'care', 'parks', 'night_campus', 'school', 'school_hours')

TRAFFIC = ['Traffic', 'Vehicle']
HEALTH = ['Health and Welfare']
RECREATION = ['Property', 'Drugs/Alcohol', 'Code Violation', 'Assault/Homicide/Sex Related']
# Call groups each context interaction applies to; other calls get 0. The first ten
# (ctx_* columns) are applied in context_sources.py and listed here for reference only.
CONTEXT_APPLIES_TO = {
    'road': ['Vehicle', 'Traffic'], 'ramp': ['Vehicle', 'Traffic'], 'wet': ['Vehicle', 'Traffic'],
    'visibility': ['Vehicle', 'Traffic'], 'care': ['Health and Welfare'], 'parks': RECREATION,
    'night_campus': RECREATION, 'school': ['Juvenile'], 'school_hours': ['Juvenile'], 'fire_wind': ['Fire'],
    'crash_traffic': TRAFFIC,
    'crash_rain': TRAFFIC,
    'tree_heat': HEALTH,
    'tree_wind': TRAFFIC + ['Fire', 'Code Violation'],
    'tree_rain': ['Property'],
    'ems_target': HEALTH + ['Drugs/Alcohol'],
    'land_park_after_dark': RECREATION,
    'calendar_school': ['Juvenile', 'Other', 'Code Violation'],
    'calendar_game': ['Assault/Homicide/Sex Related', 'Traffic', 'Drugs/Alcohol'],
    'calendar_holiday': ['Domestic', 'Administrative', 'Fraud', 'Threat'],
}

# Repeat calls: gap bands of 10 min, 1 h, 6 h, 1 day and 1 week since the last call of
# the same type at the place, and a phone call 1-6 hours after one.
REPEAT_GAP_BANDS_MIN = [-np.inf, 10, 60, 360, 1440, 10080, np.inf]
PHONE_REPEAT_GAP_MIN = (60, 360)

# City-wide activity: earlier calls of the same group, or same type and channel.
ACTIVITY_GROUPS = {'group': ['InitialCaseTypeGroup'], 'channel_type': ['InitialCaseType_code', 'HowReceived_code']}
ACTIVITY_WINDOWS_MINUTES = {'1h': 60, '7d': 10080}
SHIFT_BAND_HOURS = 4    # shift_band = hour // 4: six four-hour bands

# Raw call fields also offered to the models as integer ids (<column>_id).
ID_COLUMNS = ['Grid', 'Zone', 'ReportBeat', 'ReportDistrict', 'CharacterArea', 'PostalCode', 'CensusTractID',
              'CallReceivedType', 'CallReceivedGroup']

# Fold history: priority mix of fit calls sharing these keys, smoothed toward type_p*.
HISTORY_GROUPS = {
    'channel': ['InitialCaseType_code', 'HowReceived_code'],
    'zone': ['InitialCaseType_code', 'Zone'],
    'repeat': ['InitialCaseType_code', 'HowReceived_code', 'repeat_band'],
    'shift': ['InitialCaseType_code', 'HowReceived_code', 'shift_band'],
}
HISTORY_PSEUDO_ROWS = 30.0


# =============================================================================
# 4. Prepared context (prepared/ folder)
# =============================================================================
def _align_to_calls(table: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Reorder a table keyed by PrimaryKey to the row order of ``calls``, as float32."""
    table.index = table.index.str.strip()
    if not table.index.is_unique or set(table.index) != set(calls.PrimaryKey):
        raise ValueError('Prepared keys do not match train and test')
    return table.loc[calls.PrimaryKey].reset_index(drop=True).astype('float32')


def _lagged_event_count(call_days, event_days, window_days, weights=None):
    """Events (or summed event weights) in the ``window_days`` days ending EVENT_LAG_DAYS before each call.

    A call on day t counts events dated t-30-window_days through t-31: never the call day
    itself, nor the month before it.
    """
    order = np.argsort(event_days)
    event_days = event_days[order]
    end = call_days - EVENT_LAG_DAYS
    hi = np.searchsorted(event_days, end, side='right')
    lo = np.searchsorted(event_days, end - window_days, side='right')
    if weights is None:
        return hi - lo
    cumulative = np.r_[0., np.cumsum(weights[order])]
    return cumulative[hi] - cumulative[lo]


def _public_context_features(npz_path, calls, local_time, hourly_temperature):
    """Tract-level crash, EMS, tree and park features, plus the previous hour's temperature.

    Returns (features, day): a dict of float64 arrays, one value per call, and each
    call's day number since DAY_ZERO. Values are NaN for calls without a known census
    tract with land area, except ems_city30 and air_prev_temp, which are city-wide.
    """
    with np.load(npz_path, allow_pickle=False) as src:
        pub = {k: src[k] for k in src.files}
    pub.pop('sources')
    day = (local_time - DAY_ZERO).dt.days.to_numpy()
    tract = calls.CensusTractID.fillna(-1).astype('int64')
    loc = pd.Index(pub['tract']).get_indexer(tract)
    land = pub['land'][loc]
    valid_tract = (loc >= 0) & (land > 0)

    def tract_value(x):
        return np.where(valid_tract, x, np.nan)

    features = {k: np.zeros(len(day)) for k in ['crash_90', 'crash_365', 'crash_injury_rate', 'crash_night_rate',
                                                'ems_local30', 'ems_local90', 'ems_local365']}
    for code, rows in tract.groupby(tract).indices.items():
        call_days = day[rows]
        # Crashes located in this tract: counts, and the share with injuries / at night.
        match = pub['crash_tract'] == code
        dates = pub['crash_day'][match]
        for n in CRASH_WINDOWS_DAYS:
            features[f'crash_{n}'][rows] = _lagged_event_count(call_days, dates, n)
        for k in ['injury', 'night']:
            a = pub[k][match].astype(float)
            b = np.isfinite(a)  # crashes whose injury / night value is known
            features['crash_' + k + '_rate'][rows] = (
                _lagged_event_count(call_days, dates[b], CRASH_RATE_WINDOW_DAYS, a[b])
                / np.maximum(1, _lagged_event_count(call_days, dates[b], CRASH_RATE_WINDOW_DAYS)))
        # Area-weighted EMS exposure estimate, never an inferred individual incident:
        # each EMS record counts with the share of its H3 hexagon that overlaps this tract.
        mask = pub['overlap_tract'] == code
        weights = np.zeros(int(pub['cell'].max()) + 1)
        weights[pub['overlap_cell'][mask]] = pub['weight'][mask]
        for n in EMS_WINDOWS_DAYS:
            features['ems_local' + str(n)][rows] = _lagged_event_count(call_days, pub['ems_day'], n, weights[pub['cell']])
    for k in features:
        features[k] = tract_value(features[k])
    features['ems_city30'] = _lagged_event_count(day, pub['ems_day'], CITY_EMS_WINDOW_DAYS)
    # Recent rate relative to the long-run rate over the same number of days (1 = usual).
    features['ems_trend'] = (1 + features['ems_local30']) / (1 + features['ems_local365'] * 30 / 365)
    features['crash_trend'] = (1 + features['crash_90']) / (1 + features['crash_365'] * 90 / 365)
    features['tree_density'] = tract_value(pub['trees'][loc] / np.maximum(MIN_LAND_KM2, land))  # trees per km2
    features['land_park_share'] = tract_value(pub['parks'][loc])
    features['land_km2'] = tract_value(land)
    # The ERA5 reanalysis temperature (Open-Meteo archive) of the hour before the call:
    # the median over the calls in each hour, read from the hour before the call (NaN if
    # no calls). ERA5 is public weather; it is not tied to any call or priority.
    hours = local_time.dt.floor('h')
    temperature = hourly_temperature.groupby(hours).median()
    features['air_prev_temp'] = temperature.reindex(hours - pd.Timedelta(hours=1)).to_numpy()
    return features, day


def _add_public_interactions(context, features, groups, local_time):
    """Add the interaction columns of CONTEXT_APPLIES_TO to ``context``, in place."""
    after_dark = (local_time.dt.hour >= 20) | (local_time.dt.hour < 6)
    values = {
        'crash_traffic': features['crash_365'],
        'crash_rain': features['crash_90'] * context.air_rain6,
        'tree_heat': features['tree_density'] * np.maximum(0, features['air_prev_temp'] - HEAT_START_C),
        'tree_wind': features['tree_density'] * context.air_gust,
        'tree_rain': features['tree_density'] * context.air_rain6,
        'ems_target': features['ems_local90'],
        'land_park_after_dark': features['land_park_share'] * after_dark,
        'calendar_school': context.asu_in_session,
        'calendar_game': context.asu_home_game_day,
        'calendar_holiday': context.is_holiday,
    }
    for name, value in values.items():
        context[name] = np.where(groups.isin(CONTEXT_APPLIES_TO[name]), value, 0.)


def _blank_unreliable_context(context, location):
    """Set context values that cannot be trusted to NaN, in place.

    Location-based columns are blanked for calls without coordinates or outside Tempe;
    SVI values outside 0-1 (the source marks missing data with -999) are blanked too.
    """
    located = location.geo_missing.eq(0) & location.geo_outside.eq(0)
    for c in context:
        valid = context[c].notna()
        if c.startswith(LOCATION_PREFIXES) or c.removeprefix('ctx_') in LOCATION_CTX:
            valid &= located
        if c.startswith('svi_'):
            valid &= context[c].between(0, 1)
        context.loc[~valid, c] = np.nan


# =============================================================================
# 5. Repeat-call and activity features
# =============================================================================
def _add_repeat_features(calls, local_time):
    """Add repeat-call columns to ``calls`` in place; returns their names.

    A repeat is an earlier call with the same type at the same intersection: how long
    ago (banded), whether it came through the same channel, and calls of the same type
    and channel at the place.
    """
    gap = calls.place_type_gap_min
    calls['repeat_band'] = pd.cut(gap, REPEAT_GAP_BANDS_MIN, labels=False)
    calls['same_channel'] = _equal_where_known(calls.place_type_prev_channel_code, calls.HowReceived_code)
    calls['phone_repeat'] = ((calls.HowReceived == CHANNELS['phone'])
                             & gap.between(*PHONE_REPEAT_GAP_MIN)).fillna(False).astype(int)
    g = calls.groupby(['place', 'InitialCaseType_code', 'HowReceived_code'], sort=False)
    calls['channel_gap'] = _minutes(local_time - g.local_time.shift())
    calls['channel_count'] = g.cumcount()
    # Share of the place's calls in the last 6 hours that had this type, smoothed (1 of 2 with none).
    calls['type_fraction'] = (1 + calls.place_type_n_6h) / (2 + calls.place_n_6h)
    return ['repeat_band', 'same_channel', 'phone_repeat', 'channel_gap', 'channel_count', 'type_fraction']


def _add_activity_counts(calls):
    """Add <group>_prior_<window> counts of earlier calls city-wide, in place; returns their names."""
    seconds = _seconds_since_first_call(calls)
    names = []
    for label, keys in ACTIVITY_GROUPS.items():
        codes = _group_ids(calls, keys)
        for name, minutes in ACTIVITY_WINDOWS_MINUTES.items():
            column = f'{label}_prior_{name}'
            calls[column] = _earlier_calls_in_window(codes, seconds, minutes)
            names.append(column)
    return names


# =============================================================================
# 6. Fold split and label-based history
# =============================================================================
def _split(fold, year, quarter, local_time, y, test):
    """Row positions (fit, ref, val) for a fold.

    Folds 1-4: fit on every call before 2024 quarter ``fold`` and validate on that quarter.
    Fold 5: fit on every labelled call and use the test calls as ``val``. ``ref`` is the
    fit rows since CURRENT_REGIME_START; build_matrix does not use it.
    """
    fit = np.flatnonzero((year < LAST_TRAIN_YEAR) | ((year == LAST_TRAIN_YEAR) & (quarter < fold)))
    val = np.flatnonzero((year == LAST_TRAIN_YEAR) & (quarter == fold)) if fold < FINAL_FOLD else test
    assert local_time.iloc[fit].max() < local_time.iloc[val].min() and (y[fit] >= 0).all()
    ref = fit[(local_time.iloc[fit] >= CURRENT_REGIME_START).to_numpy()]
    return fit, ref, val


def _with_fold_history(calls, fit_rows, y):
    """Label-based features plus HISTORY_GROUPS shares, all from ``fit_rows`` labels.

    Returns (frame, names of the history columns).
    """
    frame = with_label_based_features(calls, fit_rows)
    prior = frame[['type_p' + str(c) for c in PRIORITY_LABELS]].to_numpy()
    quarter = _calendar_quarter(calls)
    history = {}
    for name, keys in HISTORY_GROUPS.items():
        counts = _out_of_quarter_counts(_group_ids(calls, keys), y, quarter, fit_rows)
        shares = _smoothed_shares(counts, prior, HISTORY_PSEUDO_ROWS)
        history[name + '_n'] = counts.sum(axis=1)
        for i in range(N_CLASSES):
            history[name + '_share_' + str(PRIORITY_LABELS[i])] = shares[:, i]
    return frame.join(pd.DataFrame(history, dtype='float32')), list(history)


# =============================================================================
# Entry point
# =============================================================================
def build_matrix(root, data, ids, profiles, original=None, fold=5):
    """Model inputs for every call, plus the fit and validation rows of ``fold``.

    root: project folder containing prepared/.
    data: folder with train.csv and test.csv.
    ids: test PrimaryKeys in submission order.
    profiles: {model name: list of input columns}; the matrix holds their union.
    original: unused.
    fold: 1-4 validate on that quarter of 2024; 5 (FINAL_FOLD) fits on all labelled calls.

    Returns (matrix, fit, val, y, day, cats):
    matrix: one float32 row per call in time order (category codes as int32);
    fit, val: row positions to fit on and to predict (for fold 5, val is the test calls
    in ``ids`` order); y: class index per call (UNLABELLED for test calls);
    day: day number since DAY_ZERO per call; cats: names of the categorical columns.
    """
    calls = with_label_free_features(load_calls(data))
    test = pd.Index(calls.PrimaryKey).get_indexer(ids)
    y = calls.target.to_numpy(dtype=int)
    assert (test >= 0).all() and (y[test] == UNLABELLED).all() and len(test) == sum(y < 0)
    local_time = calls.local_time
    year = local_time.dt.year.to_numpy()
    quarter = local_time.dt.quarter.to_numpy()
    assert np.array_equal(y < 0, year == TEST_YEAR) and year.min() == FIRST_YEAR

    # Prepared files from the notebook (features.pkl) and context_sources.py (features.csv.gz).
    prepared = root / 'prepared'
    notebook = pd.read_pickle(prepared / 'features.pkl').set_index('PrimaryKey')
    legacy = _align_to_calls(notebook.filter(regex=LEGACY_FEATURES), calls).add_prefix('legacy_')
    calls = calls.join(legacy)
    del legacy
    base = _align_to_calls(notebook.filter(regex=NOTEBOOK_CONTEXT), calls)
    del notebook
    ext = _align_to_calls(pd.read_csv(prepared / 'features.csv.gz', index_col='PrimaryKey'), calls)
    context = pd.concat([base, ext], axis=1).replace([np.inf, -np.inf], np.nan)
    groups = calls.InitialCaseTypeGroup.fillna('Unknown')

    # Tract-level public context and its interactions with call groups.
    features, day = _public_context_features(prepared / 'public_context_features.npz', calls, local_time,
                                             base['wx_temperature_2m'])
    context = pd.concat([context.drop(columns='wx_temperature_2m'), pd.DataFrame(features, dtype='float32')], axis=1)
    _add_public_interactions(context, features, groups, local_time)
    del features
    _blank_unreliable_context(context, ext)

    wanted = list(dict.fromkeys(c for names in profiles.values() for c in names))
    # Raw call fields belong to calls. A contextual cache must never replace
    # their canonical values or add duplicate copies of them.
    public = [c for c in dict.fromkeys(context.columns) if c in wanted and c not in calls.columns]
    if not context.columns.is_unique:
        raise ValueError("Context cache contains duplicate column names; rebuild it before inference.")
    calls = calls.join(context[public], validate='one_to_one').copy()
    del base, ext, context

    _add_repeat_features(calls, local_time)
    _add_activity_counts(calls)
    calls['shift_band'] = calls.hour // SHIFT_BAND_HOURS
    calls = calls.join(pd.DataFrame({c + '_id': _codes(calls[c]) for c in ID_COLUMNS}))
    cats = CATEGORICAL_FEATURES + [c + '_id' for c in ID_COLUMNS]

    fit, _, val = _split(fold, year, quarter, local_time, y, test)
    full_frame = _with_fold_history(calls, fit, y)[0]
    missing = [c for c in wanted if c not in full_frame]
    if missing:
        raise ValueError("Downloaded data cannot reconstruct the saved model inputs. Missing features: "
                         + ", ".join(missing) + ". Do not substitute unrelated features.")
    matrix = full_frame.loc[:, wanted].astype('float32')
    matrix = matrix.astype({c: 'int32' for c in set(cats) & set(matrix)})
    if fold == FINAL_FOLD and not np.array_equal(calls.PrimaryKey.iloc[val].to_numpy(), ids.to_numpy()):
        raise ValueError("Test order mismatch")
    return matrix, fit, val, y, day, cats

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import time as clock
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

THREADS = int(os.getenv('SLURM_CPUS_PER_TASK', '8'))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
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
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


# Feature snapshot for the original 2022-24 fit, with the original column order.
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
PRIORITY_LABELS = np.array([1, 2, 3, 4, 5, 6, 9])
N_CLASSES = len(PRIORITY_LABELS)
P1_INDEX = 0
UNLABELLED = -1
NO_GROUP = -1
ID_COLUMN = "PrimaryKey"
TARGET_COLUMN = "Priority"

INCIDENT_YEAR_DIGITS = slice(2, 6)
INCIDENT_COUNTER_DIGITS = slice(6, None)

LOCAL_TIMEZONE = "America/Phoenix"
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S+00"
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 1440
QUARTERS_PER_YEAR = 4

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
LETTER_CODE_SUFFIX = "ALPHA"
CHANNELS = {"911": "9", "officer": "S", "phone": "T"}

TIME_ORDER = ["local_time", "incident_year", "incident_counter"]
CREATION_ORDER = ["incident_year", "incident_counter"]

COORDINATE_DECIMALS = 5
HISTORY_WINDOWS_MINUTES = {"1h": 60, "6h": 360, "24h": 1440, "7d": 10080}
CITY_WINDOWS_MINUTES = {"1h": 60, "6h": 360}
EMERGENCY_TYPE_MIN_P1_SHARE = 0.5

CASE_TYPE_PSEUDO_ROWS = 20.0
PLACE_TYPE_PSEUDO_ROWS = 5.0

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

def clock_features(calls: pd.DataFrame) -> pd.DataFrame:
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
    return pd.Categorical(values.astype("string").fillna(MISSING_CATEGORY)).codes

def place_column(calls: pd.DataFrame) -> pd.DataFrame:
    """Coordinates are published snapped to the nearest intersection, so equal coordinates mean 'same place'."""
    latitude = calls["Latitude"].round(COORDINATE_DECIMALS).astype(str)
    longitude = calls["Longitude"].round(COORDINATE_DECIMALS).astype(str)
    place = (latitude + "," + longitude).where(calls["Latitude"].notna())
    return pd.DataFrame({"place": place})

def entry_delay_features(calls: pd.DataFrame) -> pd.DataFrame:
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
    """Requires rows in time order."""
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

def with_label_based_features(calls: pd.DataFrame, fit_rows: np.ndarray) -> pd.DataFrame:
    return calls.join(label_based_features(calls, fit_rows))

def label_based_features(calls: pd.DataFrame, fit_rows: np.ndarray) -> pd.DataFrame:
    """Priority-share features computed from the labels of `fit_rows` only."""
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
    counts = np.zeros((n_groups, N_CLASSES))
    np.add.at(counts, (group_ids, target), 1.0)
    return counts

def _smoothed_shares(counts: np.ndarray, prior_shares: np.ndarray, pseudo_rows: float) -> np.ndarray:
    total = counts.sum(axis=1, keepdims=True)
    return (counts + pseudo_rows * prior_shares) / (total + pseudo_rows)

def _share_columns(prefix: str, shares: np.ndarray, index: pd.Index) -> pd.DataFrame:
    names = [f"{prefix}_p{label}" for label in PRIORITY_LABELS]
    return pd.DataFrame(shares, columns=names, index=index)

CATEGORICAL_FEATURES = [f"{column}_code" for column in CODED_COLUMNS]
CALL_FEATURES = CATEGORICAL_FEATURES + ["code_number", "hour", "minute_of_day", "day_of_week", "minute_of_week"]


def build_matrix(root, data, ids, profiles, original=None, fold=5):
    calls=with_label_free_features(load_calls(data))
    test=pd.Index(calls.PrimaryKey).get_indexer(ids)
    y=calls.target.to_numpy(dtype=int)
    assert (test>=0).all() and (y[test]==-1).all() and len(test)==sum(y<0)
    time=calls.local_time
    year=time.dt.year.to_numpy()
    quarter=time.dt.quarter.to_numpy()
    assert np.array_equal(y<0,year==2025) and year.min()==2022
    cache=root/'prepared'/'features.csv.gz'
    def align(df):
        df.index=df.index.str.strip()
        if not df.index.is_unique or set(df.index)!=set(calls.PrimaryKey):
            raise ValueError('Prepared keys do not match train and test')
        return df.loc[calls.PrimaryKey].reset_index(drop=True).astype('float32')
    base=pd.read_pickle(root/'prepared'/'features.pkl').set_index('PrimaryKey')
    legacy=align(base.filter(regex='^(kw_|ct_suffixR$|ct_is_alpha$|n_(city|zone|type|typezone|typegrid|grid|ll|lltype)_|s_prev_|has_ll$|weekend$|doy$)')).add_prefix('legacy_')
    calls=calls.join(legacy)
    del legacy
    base=align(base.filter(regex='^(wx_temperature_2m|is_holiday|asu_in_session|asu_home_game_day|svi_|km_|game_|session_|late_)'))
    ext=align(pd.read_csv(cache,index_col='PrimaryKey'))
    context=pd.concat([base,ext],axis=1).replace([np.inf,-np.inf],np.nan)
    groups=calls.InitialCaseTypeGroup.fillna('Unknown')
    recreation=['Property','Drugs/Alcohol','Code Violation','Assault/Homicide/Sex Related']
    targets={'road':['Vehicle','Traffic'],'ramp':['Vehicle','Traffic'],'wet':['Vehicle','Traffic'],
             'visibility':['Vehicle','Traffic'],'care':['Health and Welfare'],'parks':recreation,
             'night_campus':recreation,'school':['Juvenile'],'school_hours':['Juvenile'],'fire_wind':['Fire']}
    # %% Historical public context and interactions
    with np.load(root/'prepared'/'public_context_features.npz',allow_pickle=False) as src:
        pub={k:src[k] for k in src.files}
    pub.pop('sources')
    day=(time-pd.Timestamp('2010-01-01')).dt.days.to_numpy()
    tract=calls.CensusTractID.fillna(-1).astype('int64')
    loc=pd.Index(pub['tract']).get_indexer(tract)
    land=pub['land'][loc]
    valid_tract=(loc>=0)&(land>0)
    def tract_value(x):
        return np.where(valid_tract,x,np.nan)
    def rolling_count(rows,dates,n,weights=None):
        # Count days t-30-n through t-31, never the call day.
        order=np.argsort(dates)
        dates=dates[order]
        end=day[rows]-31
        hi=np.searchsorted(dates,end,side='right')
        lo=np.searchsorted(dates,end-n,side='right')
        if weights is None: return hi-lo
        cum=np.r_[0.,np.cumsum(weights[order])]
        return cum[hi]-cum[lo]
    features={k:np.zeros(len(day)) for k in ['crash_90','crash_365','crash_injury_rate','crash_night_rate','ems_local30','ems_local90','ems_local365']}
    for code,rows in tract.groupby(tract).indices.items():
        match=pub['crash_tract']==code
        dates=pub['crash_day'][match]
        for n in [90,365]:
            features[f'crash_{n}'][rows]=rolling_count(rows,dates,n)
        for k in ['injury','night']:
            a=pub[k][match].astype(float)
            b=np.isfinite(a)
            features['crash_'+k+'_rate'][rows]=rolling_count(rows,dates[b],365,a[b])/np.maximum(1,rolling_count(rows,dates[b],365))
        # Area-weighted EMS exposure estimate, never an inferred individual incident.
        mask=pub['overlap_tract']==code
        weights=np.zeros(int(pub['cell'].max())+1)
        weights[pub['overlap_cell'][mask]]=pub['weight'][mask]
        for n in [30,90,365]:
            features['ems_local'+str(n)][rows]=rolling_count(rows,pub['ems_day'],n,weights[pub['cell']])
    for k in features: features[k]=tract_value(features[k])
    features['ems_city30']=rolling_count(slice(None),pub['ems_day'],30)
    features['ems_trend']=(1+features['ems_local30'])/(1+features['ems_local365']*30/365)
    features['crash_trend']=(1+features['crash_90'])/(1+features['crash_365']*90/365)
    features['tree_density']=tract_value(pub['trees'][loc]/np.maximum(.001,land))
    features['land_park_share']=tract_value(pub['parks'][loc])
    features['land_km2']=tract_value(land)
    # Previous observed hourly temperature only, never a future observation.
    hours=time.dt.floor('h')
    temperature=base.pop('wx_temperature_2m').groupby(hours).median()
    features['air_prev_temp']=temperature.reindex(hours-pd.Timedelta(hours=1)).to_numpy()
    context=pd.concat([context.drop(columns='wx_temperature_2m'),pd.DataFrame(features,dtype='float32')],axis=1)
    def interact(name,value,applicable):
        targets[name]=applicable
        context[name]=np.where(groups.isin(applicable),value,0.)
    traffic=['Traffic','Vehicle']
    health=['Health and Welfare']
    interact('crash_traffic',features['crash_365'],traffic)
    interact('crash_rain',features['crash_90']*context.air_rain6,traffic)
    interact('tree_heat',features['tree_density']*np.maximum(0,features['air_prev_temp']-35),health)
    interact('tree_wind',features['tree_density']*context.air_gust,traffic+['Fire','Code Violation'])
    interact('tree_rain',features['tree_density']*context.air_rain6,['Property'])
    interact('ems_target',features['ems_local90'],health+['Drugs/Alcohol'])
    interact('land_park_after_dark',features['land_park_share']*((time.dt.hour>=20)|(time.dt.hour<6)),recreation)
    interact('calendar_school',context.asu_in_session,['Juvenile','Other','Code Violation'])
    interact('calendar_game',context.asu_home_game_day,['Assault/Homicide/Sex Related','Traffic','Drugs/Alcohol'])
    interact('calendar_holiday',context.is_holiday,['Domestic','Administrative','Fraud','Threat'])
    del features,pub
    for c in context:
        valid=context[c].notna()
        if c.startswith(('km_','game_','session_','late_','map_')) or c.removeprefix('ctx_') in ('road','ramp','care','parks','night_campus','school','school_hours'):
            valid &= ext.geo_missing.eq(0) & ext.geo_outside.eq(0)
        if c.startswith('svi_'): valid &= context[c].between(0,1)
        context.loc[~valid,c]=np.nan
    wanted = list(dict.fromkeys(c for names in profiles.values() for c in names))
    # Raw call fields belong to calls. A contextual cache must never replace
    # their canonical values or add duplicate copies of them.
    public = [c for c in dict.fromkeys(context.columns) if c in wanted and c not in calls.columns]
    if not context.columns.is_unique:
        raise ValueError("Context cache contains duplicate column names; rebuild it before inference.")
    calls=calls.join(context[public], validate='one_to_one').copy()
    del base,ext,context
    # %% Repeat context and fold-specific histories
    # Conjunction of matching type, reporting channel and same intersection.
    type_col='InitialCaseType_code'
    gap=calls.place_type_gap_min
    calls['repeat_band']=pd.cut(gap,[-np.inf,10,60,360,1440,10080,np.inf],labels=False)
    calls['same_channel']=_equal_where_known(calls.place_type_prev_channel_code,calls.HowReceived_code)
    calls['phone_repeat']=((calls.HowReceived=='T') & gap.between(60,360)).fillna(False).astype(int)
    g=calls.groupby(['place',type_col,'HowReceived_code'],sort=False)
    calls['channel_gap']=_minutes(time-g.local_time.shift())
    calls['channel_count']=g.cumcount()
    calls['type_fraction']=(1+calls.place_type_n_6h)/(2+calls.place_n_6h)
    extra=['repeat_band','same_channel','phone_repeat','channel_gap','channel_count','type_fraction']
    seconds=_seconds_since_first_call(calls)
    activity=[]
    for label,keys in [('group',['InitialCaseTypeGroup']),('channel_type',[type_col,'HowReceived_code'])]:
        codes=_group_ids(calls,keys)
        for name,minutes in [('1h',60),('7d',10080)]:
            col=f'{label}_prior_{name}'
            calls[col]=_earlier_calls_in_window(codes,seconds,minutes)
            activity.append(col)
    calls['shift_band']=calls.hour//4
    def split(j):
        fit=np.flatnonzero((year<2024)|((year==2024)&(quarter<j)))
        val=np.flatnonzero((year==2024)&(quarter==j)) if j<5 else test
        assert time.iloc[fit].max()<time.iloc[val].min() and (y[fit]>=0).all()
        ref=fit[(time.iloc[fit]>=CURRENT_REGIME_START).to_numpy()]
        return fit,ref,val
    def frame_for(ref):
        frame=with_label_based_features(calls,ref)
        prior=frame[['type_p'+str(c) for c in PRIORITY_LABELS]].to_numpy()
        hist={}
        for name,keys in [('channel',[type_col,'HowReceived_code']),('zone',[type_col,'Zone']),('repeat',[type_col,'HowReceived_code','repeat_band']),('shift',[type_col,'HowReceived_code','shift_band'])]:
            cnt=_out_of_quarter_counts(_group_ids(calls,keys),y,_calendar_quarter(calls),ref)
            rates=_smoothed_shares(cnt,prior,30)
            hist[name+'_n']=cnt.sum(axis=1)
            for i in [0,1,2,3,4,5,6]: hist[name+'_share_'+str(PRIORITY_LABELS[i])]=rates[:,i]
        return frame.join(pd.DataFrame(hist,dtype='float32')),list(hist)
    map_columns=['Grid','Zone','ReportBeat','ReportDistrict','CharacterArea','PostalCode','CensusTractID','CallReceivedType','CallReceivedGroup']
    calls=calls.join(pd.DataFrame({c+'_id':_codes(calls[c]) for c in map_columns}))
    cats=CATEGORICAL_FEATURES+[c+'_id' for c in map_columns]
    fit, _, val = split(fold)
    full_frame = frame_for(fit)[0]
    missing = [c for c in wanted if c not in full_frame]
    if missing:
        raise ValueError("Downloaded data cannot reconstruct the saved model inputs. Missing features: "
                         + ", ".join(missing) + ". Do not substitute unrelated features.")
    matrix = full_frame.loc[:,wanted].astype('float32')
    matrix = matrix.astype({c:'int32' for c in set(cats)&set(matrix)})
    if fold == 5 and not np.array_equal(calls.PrimaryKey.iloc[val].to_numpy(),ids.to_numpy()):
        raise ValueError("Test order mismatch")
    return matrix, fit, val, y, day, cats



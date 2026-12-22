"""Call cleaning, call-history features and the prepared feature table.

Role in the pipeline
--------------------
The notebook (section 2) first creates the prepared/ folder, then calls these functions
once, in this order:

1. ``read_calls`` reads data/train.csv and data/test.csv as published.
2. ``combine_calls`` cleans both tables (``clean``), checks their years and stacks them
   into one table of calls in time order. Test calls get Priority -1.
3. ``audit_columns`` gives every raw column a decision (keep, derive or drop; "target"
   for Priority) with a reason, and writes prepared/column_audit.csv.
4. ``add_call_history`` adds features computed from the calls alone: parts of the
   call-type code, keyword flags from the call-type description, local clock fields,
   counts of earlier calls close in time and place, the previous call by PrimaryKey
   number, and the last hour's call volume compared with the same hour in earlier weeks.
5. ``open_world.build`` (a separate module) computes calendar and downloaded context
   columns, which the notebook joins to the calls.
6. ``select_features`` turns the text columns into categories and lists the candidate
   features. With screening on, it also screens them (``screen_features``) and writes
   prepared/feature_screening.csv.
7. ``save_prepared`` writes prepared/features.pkl and the other prepared files.

Each file is written as soon as its step is done, in the same order as in the original
notebook cells, so a step that fails leaves the same files in prepared/ as the original
cells did. The notebook passes its switches as arguments (smoke and run_screening here,
fetch_external and use_unused_external in open_world): none of the functions it calls
reads an environment variable.

feature_pipeline.build_matrix later reads features.pkl and matches its rows to the
calls by PrimaryKey. Of the columns made in this module, the saved models read only
ct_is_alpha, ct_suffixR, the 12 kw_* flags, doy, weekend, has_ll, the n_* counts except
n_group_ll_30m, and the four s_prev_* gaps. Every other column is computed but not used
by the saved models. Keep every formula and constant as it is: the trained models
depend on these values, so a change here means retraining.

No feature reads the Priority labels. Only the optional screening uses them, to screen
features. lightgbm and scikit-learn are imported inside ``screen_features``, so the
notebook can run ``from utils import call_preparation`` before they are installed.
"""
from pathlib import Path
import importlib.util, json, os
import numpy as np
import pandas as pd

# =============================================================================
# Libraries and folders
# =============================================================================
# Optional libraries reported by library_status(), in this order.
OPTIONAL_LIBRARIES = ["requests", "lightgbm", "sklearn", "scipy", "holidays"]

# Kept from the original setup cell, which set this switch but never read it. Not used.
UNUSED_TARGET_DOWNLOAD = False


def have(module_name):
    """True if ``module_name`` is installed (checked without importing it)."""
    return importlib.util.find_spec(module_name) is not None


def library_status():
    """{library name: installed?} for OPTIONAL_LIBRARIES, as the original setup cell printed it."""
    return {m: have(m) for m in OPTIONAL_LIBRARIES}


def project_root():
    """Return the project folder; locates it when this code runs outside the notebook.

    The notebook passes its folders directly and does not call this. Order of search:
    the PROJECT_ROOT environment variable; else the nearest folder, from the working
    directory upwards, that is named Data4Camp or holds both notebooks/ and src/; else
    the working directory.
    """
    explicit = os.environ.get("PROJECT_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if p.name == "Data4Camp" or ((p / "notebooks").is_dir() and (p / "src").is_dir()):
            return p
    return here


def find_data_dir(root, explicit=None):
    """Return the folder with train.csv and test.csv; locates it when this code runs outside the notebook.

    The notebook passes its data folder directly and does not call this. Candidates, in
    order: ``explicit`` (default: the DATA_DIR environment variable), /kaggle/input,
    root/data, root, the working directory and each of its parents. A candidate that
    holds both files directly is returned; otherwise it is searched recursively and the
    first train.csv (in sorted path order) with a test.csv beside it decides. Raises
    FileNotFoundError when no candidate has the files.
    """
    if explicit is None:
        explicit = os.environ.get("DATA_DIR")
    root = Path(root)
    candidates = ([Path(explicit).expanduser()] if explicit else []) + [
        Path("/kaggle/input"), root / "data", root,
        Path.cwd(), *Path.cwd().resolve().parents,
    ]
    seen = set()
    for folder in candidates:
        folder = folder.resolve()
        if folder in seen or not folder.exists():
            continue
        seen.add(folder)
        if (folder / "train.csv").exists() and (folder / "test.csv").exists():
            return folder
        if folder.exists():
            hits = [h for h in sorted(folder.rglob("train.csv")) if (h.parent / "test.csv").exists()]
            if hits:
                return hits[0].parent
    raise FileNotFoundError("train.csv / test.csv not found. Set DATA_DIR or place them under Data4Camp/data/")


def _save_csv(frame, out_dir, file_name):
    """Write ``frame`` without its index to out_dir/file_name, creating out_dir if needed; returns nothing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / file_name, index=False)


# =============================================================================
# 1. Read, clean and combine the calls
# =============================================================================
# Text columns, stored as stripped Python strings with "NA" for a missing value.
RAW_TEXT = ["InitialCaseType", "Zone", "Grid", "HowReceived", "CharacterArea", "ReportDistrict", "ReportBeat",
            "CallReceivedType", "CallReceivedGroup", "InitialCaseTypeTrans", "InitialCaseTypeGroup", "OccurrenceWeekday"]

# OccurrenceDatetime looks like "2022/03/18 12:47:46+00": UTC, parsed after removing "+00".
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S"
LOCAL_TIMEZONE = "America/Phoenix"  # Arizona: UTC-7 all year, no daylight saving time

TRAIN_YEARS = {2022, 2023, 2024}    # years of the labelled training calls
TEST_YEARS = {2025}                 # test.csv may hold only these years
SMOKE_FRACTION = 0.03               # share of the calls kept in a SMOKE run (a quick pipeline check)


def read_calls(data_dir):
    """Return ``(train_raw, test_raw)``: train.csv and test.csv from ``data_dir``, as published."""
    data_dir = Path(data_dir)
    train_raw = pd.read_csv(data_dir / "train.csv", low_memory=False)
    test_raw = pd.read_csv(data_dir / "test.csv", low_memory=False)
    return train_raw, test_raw


def clean(df):
    """Return a cleaned copy of a raw call table.

    PrimaryKey is stripped and upper-cased, and the RAW_TEXT columns become stripped
    strings ("NA" when missing). Adds dt (the UTC timestamp), dtl (the same instant in
    Arizona time), kyear and seq (the year and the running number inside PrimaryKey:
    "TE202229313" gives 2022 and 29313) and data_year (OccurrenceYear, or kyear where
    OccurrenceYear is missing).
    """
    df = df.copy()
    df["PrimaryKey"] = df["PrimaryKey"].astype("string").fillna("").str.strip().str.upper()
    for c in RAW_TEXT:
        df[c] = df[c].astype("string").fillna("NA").str.strip().astype(str)
    df["dt"] = pd.to_datetime(df["OccurrenceDatetime"].str.replace("+00", "", regex=False),
                              format=TIMESTAMP_FORMAT, utc=True)
    df["dtl"] = df["dt"].dt.tz_convert(LOCAL_TIMEZONE)
    df["kyear"] = df["PrimaryKey"].str[2:6].astype(int)
    df["seq"] = df["PrimaryKey"].str[6:].astype(int)
    df["data_year"] = pd.to_numeric(df["OccurrenceYear"], errors="coerce").fillna(df["kyear"]).astype(int)
    return df


def combine_calls(train_raw, test_raw, smoke=False):
    """Clean both call tables, check their years and stack them in time order.

    Returns ``(calls, labelled, timeline)``:

    * ``calls``: every training and test call, sorted by time and then by the PrimaryKey
      number, with is_test (0 or 1), test_order (row number in test.csv; -1 for training
      calls), Priority (-1 for test calls) and row_id (position in this order; not used
      by the saved models or by any later step). With ``smoke`` a random 3% of the
      calls is kept. The original setup cell also turned the downloads off in a SMOKE
      run, so pass fetch_external=False to open_world.build as well.
    * ``labelled``: the training calls of 2024 and earlier, a slice of ``calls``.
    * ``timeline``: the year checks below, saved under "timeline" in external_status.json.

    The years come from OccurrenceYear. Prints a WARNING (with up to 10 example rows)
    when training rows lie outside 2022-2024, and an INFO line when timestamps fall in
    a different calendar year than OccurrenceYear. That happens in the last hours of a
    year, because the timestamps are UTC, seven hours ahead of Arizona. Raises
    ValueError when test.csv holds a year other than 2025.
    """
    train = clean(train_raw)
    test = clean(test_raw)
    train_years = pd.to_numeric(train_raw["OccurrenceYear"], errors="coerce").dropna().astype(int)
    test_years = pd.to_numeric(test_raw["OccurrenceYear"], errors="coerce").dropna().astype(int)
    train_timestamp_years = pd.to_datetime(train_raw["OccurrenceDatetime"], errors="coerce").dt.year
    test_timestamp_years = pd.to_datetime(test_raw["OccurrenceDatetime"], errors="coerce").dt.year
    bad_train = ~train_years.isin(TRAIN_YEARS)
    if bad_train.any():
        bad_rows = train_raw.loc[bad_train, ["PrimaryKey", "OccurrenceDatetime", "OccurrenceYear"]].head(10).to_dict("records")
        print(f"WARNING: {int(bad_train.sum()):,} labeled train rows fall outside 2022-2024; they will be excluded from supervised training.")
        print("unexpected training examples:", bad_rows)
    if not set(test_years).issubset(TEST_YEARS):
        raise ValueError(f"Unexpected test years: {sorted(set(test_years) - TEST_YEARS)}")
    boundary_train = int((train_timestamp_years != train_years).sum())
    boundary_test = int((test_timestamp_years != test_years).sum())
    if boundary_train or boundary_test:
        print(f"INFO: {boundary_train:,} train and {boundary_test:,} test timestamps cross a calendar-year boundary; using OccurrenceYear/PrimaryKey year for dataset splits.")
    timeline = {"train_years": sorted(set(train_years)), "test_years": sorted(set(test_years)),
                "timestamp_train_years": sorted(set(train_timestamp_years.dropna().astype(int))),
                "timestamp_test_years": sorted(set(test_timestamp_years.dropna().astype(int))),
                "excluded_train_years": sorted(set(train_years) - TRAIN_YEARS),
                "year_boundary_mismatches": {"train": boundary_train, "test": boundary_test}}

    train["is_test"] = 0
    train["test_order"] = -1
    test["is_test"] = 1
    test["test_order"] = np.arange(len(test), dtype=np.int64)
    test["Priority"] = -1
    calls = pd.concat([train, test[train.columns]], ignore_index=True).sort_values(["dt", "seq"]).reset_index(drop=True)
    if smoke:
        calls = calls.sample(frac=SMOKE_FRACTION, random_state=0).sort_values(["dt", "seq"]).reset_index(drop=True)
    calls["row_id"] = np.arange(len(calls))  # position in time order. Not used by the saved models or by any later step.
    labelled = calls[(calls.is_test == 0) & (calls.data_year <= max(TRAIN_YEARS))]
    return calls, labelled, timeline


# =============================================================================
# 2. Column audit
# =============================================================================
# (decision, reason) for each raw column: "keep" as a feature, "derive" (replaced by
# recomputed features), "drop" (not used) or "target" (the label). Unlisted columns
# are kept. The post-dispatch fields of Tempe's public file (FinalCaseType, UnitID1-3,
# ReportFlag, CaseStatus, ClearedBy, CallType, CallCategory, CreatedOn, LastEditedOn)
# are never downloaded or used.
COLUMN_DECISIONS = {
    "PrimaryKey": ("derive", "identifier; only its year + running number are used (creation order, gaps)"),
    "OccurrenceDatetime": ("derive", "UTC timestamp -> local hour, weekday, month, day of year, day of month, minute"),
    "OccurrenceYear": ("drop", "year itself invites drift; the Jan-May 2022 regime gets its own flag instead"),
    "OccurrenceMonth": ("derive", "recomputed from the local timestamp"),
    "OccurrenceHour": ("derive", "recomputed (checked identical)"),
    "OccurrenceWeek": ("drop", "redundant with day of year / month"),
    "OccurrenceDatePart": ("derive", "kept as day_of_month (screening decides)"),
    "OccurrenceWeekday": ("derive", "recomputed as dow"),
    "InitialCaseType": ("keep", "the call-type code: main driver; also split into number / suffix / flags"),
    "InitialCaseTypeTrans": ("derive", "text label: coarser than the code; converted to keyword flags"),
    "InitialCaseTypeGroup": ("keep", "call-type family"),
    "Priority": ("target", ""),
    "Zone": ("keep", "patrol zone"), "Grid": ("keep", "fine grid (number for trees, category for CatBoost/NN)"),
    "HowReceived": ("keep", "channel: 911, non-emergency, officer-initiated, alarm, text..."),
    "Latitude": ("keep", "obscured to intersection; missing kept with a flag"), "Longitude": ("keep", "as Latitude"),
    "CharacterArea": ("keep", "neighbourhood area"), "ReportDistrict": ("keep", "district"), "ReportBeat": ("keep", "beat"),
    "PostalCode": ("keep", "ZIP (number for trees, category for CatBoost/NN)"),
    "CensusTractID": ("keep", "tract; also the join key for Census / SVI"),
    "CallReceivedType": ("keep", "channel subtype"), "CallReceivedGroup": ("keep", "community vs officer initiated"),
}

# (column, partner): the column becomes "drop" when it codes exactly the same groups as
# its partner in the labelled calls.
DUPLICATE_CHECKS = [("CallReceivedType", "HowReceived"), ("InitialCaseTypeTrans", "InitialCaseType")]


def one_to_one(frame, a, b):
    """True if each value of column ``a`` goes with exactly one value of ``b`` in ``frame``, and vice versa."""
    x = frame[[a, b]].astype(str).drop_duplicates()
    return x[a].is_unique and x[b].is_unique


def audit_columns(train_raw, labelled, out_dir=None):
    """Return ``(audit, decisions)`` for the raw training columns.

    ``decisions`` is a copy of COLUMN_DECISIONS in which each DUPLICATE_CHECKS column
    that duplicates its partner in ``labelled`` is marked "drop". ``audit`` has one row
    per column of ``train_raw``: column, missing_% (rounded to 2 decimals), levels
    (number of distinct values), decision and reason ("keep" and "" for unlisted
    columns). With ``out_dir`` (the notebook passes prepared/), ``audit`` is also
    written to out_dir/column_audit.csv at once, as the original cell did, so the file
    is there even if a later step fails.
    """
    decisions = dict(COLUMN_DECISIONS)
    for a, b in DUPLICATE_CHECKS:
        if one_to_one(labelled, a, b):
            decisions[a] = ("drop", f"one-to-one duplicate of {b}")
    rows = []
    for c in train_raw.columns:
        d, why = decisions.get(c, ("keep", ""))
        rows.append({"column": c, "missing_%": round(100 * train_raw[c].isna().mean(), 2), "levels": train_raw[c].nunique(),
                     "decision": d, "reason": why})
    audit = pd.DataFrame(rows)
    if out_dir is not None:
        _save_csv(audit, out_dir, "column_audit.csv")
    return audit, decisions


# =============================================================================
# 3. Call-history features
# =============================================================================
# kw_<name> = 1 when the upper-cased InitialCaseTypeTrans matches the pattern.
KEYWORDS = {"kw_weapon": r"WEAPON|GUN|KNIFE|ARMED|SHOT|SHOOT", "kw_injury": r"INJUR|HURT|BLEED|UNCONSCIOUS|DOWN",
            "kw_violent": r"ASSAULT|FIGHT|ROBBERY|HOMICIDE|STAB|KIDNAP|SEX|RAPE|THREAT",
            "kw_domestic": r"FAMILY|DOMESTIC|DV", "kw_progress": r"IN PROGRESS|NOW|CURRENT",
            "kw_report": r"REPORT|LOSS|FOUND|INFORMATION|SUPPLEMENT|FOLLOW",
            "kw_alarm": r"ALARM", "kw_crisis": r"SUICID|OVERDOSE|WELFARE|MENTAL|CRISIS",
            "kw_fire": r"FIRE|SMOKE|EXPLOS", "kw_traffic": r"ACCIDENT|TRAFFIC|DUI|HAZARD|VEHICLE|PARKING",
            "kw_property": r"THEFT|BURGLARY|SHOPLIFT|STOLEN|DAMAGE|FRAUD|TRESPASS", "kw_juvenile": r"JUVENILE|RUNAWAY|CHILD"}

MINUTE, HOUR, DAY = 60, 3600, 86400                    # seconds, for the count windows
TIME_ORIGIN = pd.Timestamp("2020-01-01", tz="UTC")     # tsec = whole seconds since this instant
OLD_REGIME_END = pd.Timestamp("2022-06-01", tz="UTC")  # regime_old = 1 before this date (the Jan-May 2022 regime)
HOUR_BANDS = [-1, 5, 11, 17, 23]   # hourband 0: 00-05 h, 1: 06-11 h, 2: 12-17 h, 3: 18-23 h
PLACE_DECIMALS = 4                 # llkey rounds coordinates to 4 decimals (about 10 m)
NO_EARLIER_CALL = 1e9              # s_prev_* value (seconds) for the first call of a group
# cnt_<columns joined by "_">: number of calls in the whole table (training and test
# calls, all dates) that share these values.
COMBINATION_COUNTS = [["InitialCaseType", "HowReceived"], ["InitialCaseType", "Zone"], ["InitialCaseType", "hourband"]]


def past_count(t, groups, window):
    """For each call, the number of earlier calls of its group at most ``window`` seconds before it.

    ``t`` holds the call times in seconds, in ascending order (the calls are sorted by
    time); ``groups`` holds one group value per call. Earlier means earlier in row
    order, so a call at the same second that comes first is counted. Returns int32.
    """
    out = np.zeros(len(t), dtype=np.int32)
    for idx in pd.Series(np.arange(len(t))).groupby(np.asarray(groups), sort=False).indices.values():
        tt = t[idx]
        out[idx] = np.arange(len(idx)) - np.searchsorted(tt, tt - window, side="left")
    return out


def since_prev(t, groups):
    """For each call, the seconds since the previous call of its group (in row order).

    Returns float64, with NO_EARLIER_CALL for the first call of each group.
    """
    out = np.full(len(t), NO_EARLIER_CALL)
    for idx in pd.Series(np.arange(len(t))).groupby(np.asarray(groups), sort=False).indices.values():
        d = np.diff(t[idx].astype(float), prepend=np.nan)
        out[idx] = np.where(np.isnan(d), NO_EARLIER_CALL, d)
    return out


def keystr(df, keys):
    """The values of the ``keys`` columns joined with "|" for each row, as Python strings ("NA" when missing)."""
    k = df[keys[0]].astype("string").fillna("NA")
    for c in keys[1:]:
        k = k + "|" + df[c].astype("string").fillna("NA")
    return k.astype(str)


def _add_code_columns(calls):
    """Add the code columns to ``calls`` in place; returns nothing.

    PostalCode and CensusTractID become whole-number strings ("0" when missing) and
    Grid, CensusTractID and PostalCode get numeric copies (*_num). The call-type code
    InitialCaseType, such as "239F", is split into ct_num (239), ct_suffix ("F"; "" for
    a code of digits only; "#" for any other code, such as "XPAT"), ct_is_alpha (code
    starts with a letter) and ct_suffixR (suffix "R"). The kw_* flags come from KEYWORDS.
    Used by the saved models: ct_is_alpha, ct_suffixR and the kw_* flags; the other
    columns are not used by the saved models.
    """
    calls["PostalCode"] = calls["PostalCode"].fillna(0).astype(int).astype(str)
    calls["CensusTractID"] = calls["CensusTractID"].fillna(0).astype("int64").astype(str)
    for c in ["Grid", "CensusTractID", "PostalCode"]:
        calls[c + "_num"] = pd.to_numeric(calls[c], errors="coerce")
    code = calls["InitialCaseType"]
    calls["ct_num"] = pd.to_numeric(code.str.extract(r"^(\d+)")[0], errors="coerce")
    calls["ct_suffix"] = code.str.extract(r"^\d+([A-Z]*)$")[0].fillna("#")
    calls["ct_is_alpha"] = code.str.match(r"^[A-Z]").astype(int)
    calls["ct_suffixR"] = (calls["ct_suffix"] == "R").astype(int)
    description = calls["InitialCaseTypeTrans"].str.upper()
    for name, pattern in KEYWORDS.items():
        calls[name] = description.str.contains(pattern, regex=True).astype(int)


def _add_clock_and_place_columns(calls):
    """Add the local clock columns, tsec, regime_old, has_ll and llkey to ``calls`` in place; returns nothing.

    hour, dow (Monday = 0), month, doy, day_of_month, mod (minute of the day), weekend
    (Saturday or Sunday) and hourband (HOUR_BANDS) use Arizona time. tsec counts whole
    seconds since TIME_ORIGIN. llkey identifies the place: the coordinates rounded to
    PLACE_DECIMALS, or a key unique to the row when they are missing, so calls without
    coordinates never share a place. Used by the saved models: doy, weekend, has_ll.
    The other columns are not used by the saved models, but later steps compute with
    some of them: tsec (the counts, gaps and prev_gap_s here, and the offense and crash
    windows in open_world), llkey (the counts at the same place), hourband
    (cnt_InitialCaseType_hourband), hour, dow and mod (open_world.calendars, with doy)
    and has_ll (the crash cells and OpenStreetMap distances in open_world).
    """
    local = calls["dtl"]
    calls["hour"] = local.dt.hour
    calls["dow"] = local.dt.dayofweek
    calls["month"] = local.dt.month
    calls["doy"] = local.dt.dayofyear
    calls["day_of_month"] = local.dt.day
    calls["mod"] = calls["hour"] * 60 + local.dt.minute
    calls["weekend"] = (calls["dow"] >= 5).astype(int)
    calls["hourband"] = pd.cut(calls["hour"], HOUR_BANDS, labels=False)
    calls["tsec"] = (calls["dt"] - TIME_ORIGIN).dt.total_seconds().astype(np.int64)
    calls["regime_old"] = (calls["dt"] < OLD_REGIME_END).astype(int)
    calls["has_ll"] = calls["Latitude"].notna().astype(int)
    place = calls["Latitude"].round(PLACE_DECIMALS).astype(str) + "_" + calls["Longitude"].round(PLACE_DECIMALS).astype(str)
    calls["llkey"] = place.where(calls["has_ll"] == 1, "NA_" + calls.index.astype(str))


def _add_recent_call_counts(calls):
    """Add the n_* counts and s_prev_* gaps to ``calls`` in place; returns nothing.

    n_<group>_<window> counts the earlier calls of the same group within the window
    (``past_count``) and s_prev_<group> is the time since the group's previous call
    (``since_prev``). Groups: the whole city, zone, call type, type + zone, type + grid,
    call-type family + place, grid, place (llkey) and place + type.
    Used by the saved models: every column here except n_group_ll_30m.
    """
    t = calls["tsec"].values
    place = calls["llkey"]
    call_type, grid, zone = calls["InitialCaseType"], calls["Grid"], calls["Zone"]
    city = np.zeros(len(calls), int)  # a single group holding every call
    calls["n_city_15m"] = past_count(t, city, 15 * MINUTE)
    calls["n_city_60m"] = past_count(t, city, HOUR)
    calls["n_zone_60m"] = past_count(t, zone.values, HOUR)
    calls["n_type_60m"] = past_count(t, call_type.values, HOUR)
    calls["n_type_24h"] = past_count(t, call_type.values, DAY)
    calls["n_typezone_30m"] = past_count(t, (call_type + "|" + zone).values, 30 * MINUTE)
    calls["n_typegrid_30m"] = past_count(t, (call_type + "|" + grid).values, 30 * MINUTE)
    calls["n_group_ll_30m"] = past_count(t, (calls["InitialCaseTypeGroup"] + "|" + place).values, 30 * MINUTE)
    calls["n_grid_10m"] = past_count(t, grid.values, 10 * MINUTE)
    calls["n_grid_7d"] = past_count(t, grid.values, 7 * DAY)
    calls["n_ll_10m"] = past_count(t, place.values, 10 * MINUTE)
    calls["n_ll_1h"] = past_count(t, place.values, HOUR)
    calls["n_ll_30d"] = past_count(t, place.values, 30 * DAY)
    calls["n_ll_365d"] = past_count(t, place.values, 365 * DAY)
    calls["n_lltype_365d"] = past_count(t, (place + "|" + call_type).values, 365 * DAY)
    calls["s_prev_ll"] = since_prev(t, place.values)
    calls["s_prev_typegrid"] = since_prev(t, (call_type + "|" + grid).values)
    calls["s_prev_grid"] = since_prev(t, grid.values)
    calls["s_prev_city"] = since_prev(t, city)


def _add_previous_call_columns(calls):
    """Add the prev_* columns, which describe the previous call by PrimaryKey number, to ``calls`` in place; returns nothing.

    The previous call is the one created just before in the same PrimaryKey year
    (creation order). prev_type and prev_how are its InitialCaseType and HowReceived
    ("NA" for the first call of a year); prev_gap_s and prev_seq_gap are the differences
    in tsec and in running number; prev_same_place and prev_same_type flag the same
    coordinates or call type. Not used by the saved models.
    """
    order = np.lexsort((calls.seq.values, calls.kyear.values))
    by_creation = calls.iloc[order]

    def previous(column):
        """``column`` of the previous call in creation order, aligned to ``calls``; NaN for the first call of a year."""
        v = by_creation[column].shift(1)
        v[by_creation.kyear.shift(1) != by_creation.kyear] = np.nan
        return pd.Series(v.values, index=by_creation.index).reindex(calls.index)

    calls["prev_type"] = previous("InitialCaseType").astype("string").fillna("NA").astype(str)
    calls["prev_how"] = previous("HowReceived").astype("string").fillna("NA").astype(str)
    calls["prev_gap_s"] = calls.tsec - previous("tsec")
    calls["prev_seq_gap"] = calls.seq - previous("seq")
    calls["prev_same_place"] = ((calls.Latitude == previous("Latitude")) & (calls.Longitude == previous("Longitude"))).astype(int)
    calls["prev_same_type"] = (calls.InitialCaseType == calls.prev_type).astype(int)


def _add_combination_counts(calls):
    """Add the cnt_* columns (COMBINATION_COUNTS) to ``calls`` in place, as floats; returns nothing.

    Not used by the saved models.
    """
    for keys in COMBINATION_COUNTS:
        k = keystr(calls, keys)
        calls["cnt_" + "_".join(keys)] = k.map(k.value_counts()).astype(float)


def _hourly_surprise(groups, call_hours, all_hours):
    """Return ``(last_hour, usual)`` for each call, as two float arrays.

    ``last_hour`` is the number of calls of the call's group in the hour before the
    call's own hour, the last complete hour (NaN when that hour or group is not in the
    table). ``usual`` is the average of the same count one to eight weeks earlier
    (168 hours apart); it is NaN during the first 8 weeks of the table. ``call_hours``
    is each call's UTC timestamp floored to the hour; ``all_hours`` lists every hour
    from the hour before the first call to the last call.
    """
    groups = pd.Series(np.asarray(groups), index=call_hours.index)
    counts = pd.crosstab(call_hours, groups).reindex(all_hours, fill_value=0)   # one row per hour, one column per group
    usual_counts = sum(counts.shift(168 * k) for k in range(1, 9)) / 8.0        # mean of the same hour 1 to 8 weeks earlier
    hour_rows = counts.index.get_indexer(call_hours - pd.Timedelta(hours=1))    # the hour before each call's hour
    group_cols = counts.columns.get_indexer(groups.values)
    last_hour = counts.values[hour_rows, group_cols].astype(float)
    usual = usual_counts.values[hour_rows, group_cols].astype(float)
    last_hour[(hour_rows < 0) | (group_cols < 0)] = np.nan
    return last_hour, usual


def _add_surprise_columns(calls):
    """Add the surprise_* columns to ``calls`` in place; returns nothing.

    They compare the last complete hour's calls with the usual count for that weekday
    and hour (``_hourly_surprise``) for the whole city and for the call's zone: the
    difference (surprise_city, surprise_zone) and the ratio with one added to each side
    (surprise_*_ratio). The call's own hour is skipped because it is still in progress
    when the call arrives. Not used by the saved models.
    """
    call_hours = calls["dt"].dt.floor("h")
    all_hours = pd.date_range(call_hours.min() - pd.Timedelta(hours=1), call_hours.max(), freq="h", tz="UTC")
    last_hour, usual = _hourly_surprise(pd.Series("city", index=calls.index), call_hours, all_hours)
    calls["surprise_city"] = last_hour - usual
    calls["surprise_city_ratio"] = (last_hour + 1) / (usual + 1)
    last_hour, usual = _hourly_surprise(calls["Zone"], call_hours, all_hours)
    calls["surprise_zone"] = last_hour - usual
    calls["surprise_zone_ratio"] = (last_hour + 1) / (usual + 1)


def add_call_history(calls):
    """Return a copy of ``calls`` (from combine_calls) with the features computed from the calls alone.

    Columns are added in this order (see each helper for the details):

    1. ``_add_code_columns``: *_num copies, ct_* code parts and kw_* keyword flags.
    2. ``_add_clock_and_place_columns``: hour, dow, month, doy, day_of_month, mod,
       weekend, hourband, tsec, regime_old, has_ll and llkey.
    3. ``_add_recent_call_counts``: n_* counts of recent calls and s_prev_* gaps.
    4. ``_add_previous_call_columns``: prev_* columns about the previous call by
       PrimaryKey number.
    5. ``_add_combination_counts``: cnt_* counts over the whole table.
    6. ``_add_surprise_columns``: surprise_* columns, the last hour against earlier weeks.

    The time-based features look only at earlier calls; only the cnt_* counts use the
    whole table (training and test calls together). None reads Priority.
    """
    calls = calls.copy()
    _add_code_columns(calls)
    _add_clock_and_place_columns(calls)
    _add_recent_call_counts(calls)
    _add_previous_call_columns(calls)
    _add_combination_counts(calls)
    _add_surprise_columns(calls)
    return calls


# =============================================================================
# 4. Feature lists and optional screening
# =============================================================================
# Text columns converted to categories. select_features removes those the audit marks
# "drop"; the rest are saved as GIVEN_CAT in feature_lists.json.
GIVEN_CAT_CANDIDATES = ["InitialCaseType", "HowReceived", "CallReceivedType", "CallReceivedGroup", "InitialCaseTypeGroup",
                        "Zone", "ReportBeat", "ReportDistrict", "CharacterArea", "ct_suffix", "prev_type", "prev_how"]
# Codes with many values, also converted to categories; they are not screening candidates.
GIVEN_HICARD = ["Grid", "CensusTractID", "PostalCode"]
# Numeric candidates from the call-history step.
GIVEN_NUM = (["ct_num", "ct_is_alpha", "ct_suffixR"] + list(KEYWORDS) +
             ["hour", "dow", "month", "doy", "day_of_month", "mod", "weekend", "Latitude", "Longitude", "has_ll",
              "Grid_num", "CensusTractID_num", "PostalCode_num", "regime_old", "n_city_15m", "n_city_60m", "n_zone_60m",
              "n_type_60m", "n_type_24h", "n_typezone_30m", "n_typegrid_30m", "n_group_ll_30m", "n_grid_10m", "n_grid_7d",
              "n_ll_10m", "n_ll_1h", "n_ll_30d", "n_ll_365d", "n_lltype_365d", "s_prev_ll", "s_prev_typegrid",
              "s_prev_grid", "s_prev_city", "prev_gap_s", "prev_seq_gap", "prev_same_place", "prev_same_type",
              "cnt_InitialCaseType_HowReceived", "cnt_InitialCaseType_Zone", "cnt_InitialCaseType_hourband",
              "surprise_city", "surprise_city_ratio", "surprise_zone", "surprise_zone_ratio"])
# Candidates the screening always keeps.
CORE = {"InitialCaseType", "HowReceived", "InitialCaseTypeGroup", "ct_num", "ct_suffix", "hour", "regime_old", "has_ll"}

# Screening settings. The notebook leaves screening off, and the saved models do not
# use its results.
SCREEN_LAST_YEAR = 2023        # screen on the training calls of 2022-2023
SCREEN_MAX_ROWS = 200_000      # random sample of at most this many calls
MI_ROWS = 60000                # mutual information uses the first rows of the sample
REDUNDANT_CORRELATION = 0.98   # limit on the absolute rank correlation between numeric candidates (see screen_features)
MIN_MUTUAL_INFO = 0.002        # a candidate with at least this mutual information is kept
PRIORITIES = [1, 2, 3, 4, 5, 6, 9]  # class index i <-> priority PRIORITIES[i]
SCREEN_LGB_PARAMS = dict(objective="multiclass", num_class=7, learning_rate=0.1, num_leaves=31, min_data_in_leaf=100,
                         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
SCREEN_ROUNDS = 120            # boosting rounds per LightGBM model
SMOKE_SCREEN_ROUNDS = 30       # boosting rounds per model in a SMOKE run
NULL_MODELS = 3                # models fitted on shuffled priorities (seeds 0, 1, 2)


def _progress(iterable, **kwargs):
    """``iterable`` wrapped in a tqdm progress bar, or unchanged when tqdm is not installed."""
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, **kwargs)


def screen_features(calls, given_cat, context_columns, smoke=False):
    """Screen the candidates of the "given" and "openworld" feature sets. Not used by the saved models.

    "given" holds ``given_cat`` + GIVEN_NUM; "openworld" adds ``context_columns``. Each
    set is screened on a sample of the 2022-2023 training calls in three ways:

    1. redundancy: the numeric candidates are taken in order, and each one not already
       marked redundant marks every later candidate outside CORE whose absolute rank
       correlation with it exceeds REDUNDANT_CORRELATION. A candidate marked redundant
       marks no others: if A and B, and B and C, correlate above the limit but A and C
       do not, only B is redundant. Ranks are percentiles, with -1 for a missing value;
    2. mutual information with the priority, on the first MI_ROWS sampled calls;
    3. null importance: LightGBM gain with the true priorities against the median gain
       of NULL_MODELS models fitted on shuffled priorities.

    A candidate is kept if it is in CORE, or if it is not redundant and either beats the
    null gain (with a gain above 0) or reaches MIN_MUTUAL_INFO. Prints one line per set.
    Returns ``(screening, kept)``: ``screening`` has one row per set and candidate
    (feature_set, feature, mutual_info, gain_real, gain_null_median, redundant, keep),
    and ``kept`` maps "given" and "openworld" to their kept candidates, in order.
    """
    import lightgbm as lgb
    from sklearn.feature_selection import mutual_info_classif
    sample = calls[(calls.is_test == 0) & (calls.data_year <= SCREEN_LAST_YEAR)]
    sample = sample.sample(min(len(sample), SCREEN_MAX_ROWS), random_state=0)
    y = sample.Priority.map({c: i for i, c in enumerate(PRIORITIES)}).values
    rounds = SMOKE_SCREEN_ROUNDS if smoke else SCREEN_ROUNDS
    rows, kept = [], {}
    feature_sets = [("given", given_cat + GIVEN_NUM), ("openworld", given_cat + GIVEN_NUM + context_columns)]
    for feature_set, candidates in _progress(feature_sets, desc="feature screening"):
        cats = [c for c in candidates if c in given_cat]
        nums = [c for c in candidates if c not in given_cat]
        # 1) Redundancy among the numeric candidates (missing values ranked as -1).
        rank_corr = sample[nums].rank(pct=True).fillna(-1).corr().abs().values
        redundant = set()
        for i in range(len(nums)):
            if nums[i] in redundant:
                continue
            for j in range(i + 1, len(nums)):
                if rank_corr[i, j] > REDUNDANT_CORRELATION and nums[j] not in CORE:
                    redundant.add(nums[j])
        # 2) Mutual information: categories as their codes, missing values as -999.
        coded = sample[candidates].copy()
        for c in _progress(cats, desc=f"{feature_set}: mutual information", leave=False):
            coded[c] = coded[c].cat.codes
        coded = coded.fillna(-999)
        mi = mutual_info_classif(coded.values[:MI_ROWS], y[:MI_ROWS], discrete_features=[c in cats for c in candidates],
                                 random_state=0)
        # 3) Null importance: gain with the true priorities against gains with shuffled ones.
        params = dict(SCREEN_LGB_PARAMS)
        real_gain = lgb.train(params, lgb.Dataset(sample[candidates], y, categorical_feature=cats),
                              rounds).feature_importance("gain")
        null_gains = np.stack([lgb.train(dict(params, seed=k), lgb.Dataset(sample[candidates], np.random.RandomState(k).permutation(y),
                               categorical_feature=cats), rounds).feature_importance("gain") for k in range(NULL_MODELS)])
        null_gain = np.median(null_gains, axis=0)
        keep = []
        for k, c in enumerate(candidates):
            ok = (c in CORE) or (c not in redundant and ((real_gain[k] > null_gain[k] and real_gain[k] > 0) or mi[k] >= MIN_MUTUAL_INFO))
            rows.append({"feature_set": feature_set, "feature": c, "mutual_info": round(float(mi[k]), 5),
                         "gain_real": float(real_gain[k]), "gain_null_median": float(null_gain[k]),
                         "redundant": c in redundant, "keep": bool(ok)})
            if ok:
                keep.append(c)
        kept[feature_set] = keep
        print(f"{feature_set}: kept {len(keep)} of {len(candidates)} candidate features")
    return pd.DataFrame(rows), kept


def select_features(calls, decisions, context_columns, run_screening=False, smoke=False, out_dir=None):
    """Convert the text columns to categories and list the feature candidates.

    ``decisions`` comes from audit_columns and ``context_columns`` names the
    open_world.build columns, in order. The GIVEN_CAT, GIVEN_HICARD, prev_type and
    prev_how columns of ``calls`` become the pandas "category" dtype in place, as in
    the original cell.

    Returns ``(calls, feature_lists, screening)``:

    * ``calls``: the same frame, after the conversion.
    * ``feature_lists``: the dict saved as feature_lists.json: GIVEN_CAT, GIVEN_HICARD,
      GIVEN_NUM, OW_NUM (the context columns), KEEP_given and KEEP_openworld (the kept
      candidates of the "given" set, call columns only, and of the "openworld" set,
      call and context columns), smoke, n_rows and n_test (number of test calls).
    * ``screening``: the table from screen_features, or None when screening is skipped.
      Then KEEP_given and KEEP_openworld hold every candidate.

    Screening runs only when ``run_screening`` is true and lightgbm and scikit-learn
    are installed; otherwise this prints "screening skipped: every candidate is kept".
    ``run_screening`` defaults to False, the value the notebook always used (its setup
    cell set RUN_SCREENING to 0). When screening runs and ``out_dir`` is given (the
    notebook passes prepared/), the table is written to out_dir/feature_screening.csv
    as soon as screening ends, as in the original cell. Nothing downstream reads
    feature_lists.json: the saved models carry their own column lists in config/.
    """
    given_cat = [c for c in GIVEN_CAT_CANDIDATES if not (c in decisions and decisions[c][0] == "drop")]
    context_columns = list(context_columns)
    # prev_type and prev_how are in given_cat too, so they are converted twice; the
    # result is the same.
    for c in given_cat + GIVEN_HICARD + ["prev_type", "prev_how"]:
        calls[c] = calls[c].astype(str).astype("category")

    keep = {"given": given_cat + GIVEN_NUM, "openworld": given_cat + GIVEN_NUM + context_columns}
    screening = None
    if run_screening and have("lightgbm") and have("sklearn"):
        screening, kept = screen_features(calls, given_cat, context_columns, smoke)
        keep.update(kept)
        if out_dir is not None:
            _save_csv(screening, out_dir, "feature_screening.csv")
    else:
        print("screening skipped: every candidate is kept")
    feature_lists = {"GIVEN_CAT": given_cat, "GIVEN_HICARD": list(GIVEN_HICARD), "GIVEN_NUM": list(GIVEN_NUM),
                     "OW_NUM": context_columns, "KEEP_given": keep["given"], "KEEP_openworld": keep["openworld"],
                     "smoke": smoke, "n_rows": len(calls), "n_test": int((calls.is_test == 1).sum())}
    return calls, feature_lists, screening


# =============================================================================
# 5. Save the prepared files
# =============================================================================
# Raw date fields left out of features.pkl; dt, dtl and the clock columns hold their content.
DROPPED_COLUMNS = ["OccurrenceDatetime", "OccurrenceYear", "OccurrenceWeek", "OccurrenceDatePart", "OccurrenceWeekday"]


def save_prepared(out_dir, calls, test_raw, feature_lists, status, audit=None, screening=None):
    """Write the prepared files to ``out_dir`` (created if needed) and return the sorted names of all entries in it.

    The names include folders and the files of other steps or earlier runs, such as
    tiger/ from section 3. Files, in the order written:

    * column_audit.csv: ``audit`` from audit_columns, only when it is given;
    * feature_screening.csv: ``screening`` from select_features, only when it is given;
    * test_ids.csv: each test.csv PrimaryKey (stripped, upper-cased) with its row
      number test_order;
    * feature_lists.json: ``feature_lists`` from select_features;
    * external_status.json: ``status``, the timeline and context status entries;
    * features.pkl: ``calls`` without DROPPED_COLUMNS, read by feature_pipeline.

    The notebook leaves out ``audit`` and ``screening``: given ``out_dir``,
    audit_columns and select_features have already written those two files, as the
    original cells did. Pass them only when those steps ran without ``out_dir``. A file
    that is not written keeps its copy from an earlier run, if there is one.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if audit is not None:
        _save_csv(audit, out_dir, "column_audit.csv")
    if screening is not None:
        _save_csv(screening, out_dir, "feature_screening.csv")
    pd.DataFrame({"PrimaryKey": test_raw["PrimaryKey"].astype("string").str.strip().str.upper(),
                  "test_order": np.arange(len(test_raw), dtype=np.int64)}).to_csv(out_dir / "test_ids.csv", index=False)
    with open(out_dir / "feature_lists.json", "w") as f:
        json.dump(feature_lists, f, indent=1)
    with open(out_dir / "external_status.json", "w") as f:
        json.dump(status, f, indent=1, default=str)
    calls.drop(columns=[c for c in DROPPED_COLUMNS if c in calls.columns]).to_pickle(out_dir / "features.pkl")
    return sorted(p.name for p in out_dir.iterdir())

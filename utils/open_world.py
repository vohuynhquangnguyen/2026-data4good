"""Calendars and downloaded public context for every call (the "open-world" columns).

Role in the pipeline
--------------------
The notebook (section 2) calls ``build(calls, ...)`` once, on the output of
``call_preparation.add_call_history``. It joins the returned columns to the calls,
and ``call_preparation.save_prepared`` stores them in prepared/features.pkl. ``build``:

1. computes calendar columns from each call's local date, time and coordinates
   (``calendars``): public holidays, Arizona State University (ASU) terms, breaks and
   home football games, daylight and twilight, the moon phase and the distances to
   four landmarks;
2. when ``fetch_external`` is true, downloads public sources, one function each:

   * ``add_weather``: Open-Meteo hourly weather archive (ERA5) -> wx_* columns;
   * ``add_nws_warnings``: National Weather Service warnings of the Phoenix office,
     from the Iowa Environmental Mesonet -> nws_* flags;
   * ``add_census_acs``: Census American Community Survey 2022 by tract -> acs_*
     (optional);
   * ``add_cdc_svi``: CDC Social Vulnerability Index 2022 by tract -> svi_* (optional);
   * ``add_tempe_offenses``: Tempe General Offenses -> crime_* counts (optional);
   * ``add_tempe_crashes``: Tempe crash records -> crash_cell_365d;
   * ``add_openstreetmap``: OpenStreetMap points of interest -> osm_* (optional);

3. returns the columns (one row per call, same index as the calls) and a status entry
   per step, which the notebook saves in prepared/external_status.json.

Each source runs in its own try/except. A failure is recorded as "FAILED: <message>"
and the run continues without that source; columns added before the failure stay. The
optional sources run only when ``use_unused_external`` is true; otherwise their status
reads "SKIPPED: ...". Nothing is cached: every preparation run downloads the sources
again, so an update of the public data can change the values.

Only four columns of this step reach the saved models (USED_BY_MODELS), and
feature_pipeline turns wx_temperature_2m into air_prev_temp. Every other column is
computed but not used by the saved models. No column reads the Priority labels.

requests, holidays and scipy are imported inside the functions that use them, so the
notebook can run ``from utils import open_world`` before they are installed.
"""
import io, json, re
import numpy as np
import pandas as pd
from .call_preparation import DAY, LOCAL_TIMEZONE, TIME_ORIGIN, have

# The only columns of this step that the saved models read (through feature_pipeline).
USED_BY_MODELS = ("is_holiday", "asu_in_session", "asu_home_game_day", "wx_temperature_2m")

# =============================================================================
# Places and download addresses
# =============================================================================
TEMPE_LAT, TEMPE_LON = 33.4255, -111.9400   # Tempe city centre: weather point and sun times
BBOX = (33.31, -112.00, 33.46, -111.86)      # south, west, north, east (Tempe), for OpenStreetMap

# Tempe calls-for-service map layer. Not used: the original setup cell defined it but
# never requested it.
CFS_LAYER = "https://services.arcgis.com/lQySeXwbBg53XWDi/ArcGIS/rest/services/Calls_For_Service/FeatureServer/0/query"
OFFENSES_CSV = "https://data.tempe.gov/api/download/v1/items/1563be5b343b4f78b1163e97a9a503ad/csv?layers=0"  # Tempe General Offenses
CRASHES_CSV = "https://data.tempe.gov/api/download/v1/items/0c333bd164d64d62aa0ee6f99b1ccf82/csv?layers=0"   # Tempe crash records
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
NWS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
ACS_URL = "https://api.census.gov/data/2022/acs/acs5"
SVI_URL = "https://svi.cdc.gov/Documents/Data/2022/csv/states/Arizona.csv"
OVERPASS_ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]  # tried in order
USER_AGENT = "tempe-data4good-research"
FAILURE_MESSAGE_CHARS = 150  # a failed source's status keeps this many characters of the error

# =============================================================================
# Calendar settings
# =============================================================================
# US federal holidays (observed dates). Used only when the holidays package is not
# installed; otherwise its US holidays for Arizona in HOLIDAY_YEARS are used.
FED_HOLIDAYS = """2021-12-31 2022-01-17 2022-02-21 2022-05-30 2022-06-20 2022-07-04 2022-09-05 2022-10-10 2022-11-11
2022-11-24 2022-12-26 2023-01-02 2023-01-16 2023-02-20 2023-05-29 2023-06-19 2023-07-04 2023-09-04 2023-10-09
2023-11-10 2023-11-23 2023-12-25 2024-01-01 2024-01-15 2024-02-19 2024-05-27 2024-06-19 2024-07-04 2024-09-02
2024-10-14 2024-11-11 2024-11-28 2024-12-25 2025-01-01 2025-01-20 2025-02-17 2025-05-26 2025-06-19 2025-07-04
2025-09-01 2025-10-13 2025-11-11 2025-11-27 2025-12-25""".split()
HOLIDAY_YEARS = range(2021, 2027)
MAX_DAYS_TO_HOLIDAY = 30   # days_to_holiday is capped at this value

# ASU semesters and breaks as (first day, last day), both days included.
ASU_TERMS = [("2022-01-10", "2022-05-07"), ("2022-08-18", "2022-12-10"), ("2023-01-09", "2023-05-06"),
             ("2023-08-17", "2023-12-09"), ("2024-01-08", "2024-05-04"), ("2024-08-22", "2024-12-14"),
             ("2025-01-13", "2025-05-10"), ("2025-08-21", "2025-12-13")]
ASU_BREAKS = [("2022-03-06", "2022-03-13"), ("2022-10-08", "2022-10-11"), ("2022-11-24", "2022-11-25"),
              ("2023-03-05", "2023-03-12"), ("2023-10-07", "2023-10-10"), ("2023-11-23", "2023-11-24"),
              ("2024-03-10", "2024-03-17"), ("2024-10-12", "2024-10-15"), ("2024-11-28", "2024-11-29"),
              ("2025-03-09", "2025-03-16"), ("2025-10-11", "2025-10-14"), ("2025-11-27", "2025-11-28")]
# Days of ASU home football games.
ASU_HOME_FOOTBALL = """2022-09-01 2022-09-17 2022-09-24 2022-10-08 2022-11-05 2022-11-19 2023-08-31 2023-09-09
2023-09-16 2023-09-23 2023-10-07 2023-10-28 2023-11-18 2023-11-25 2024-08-31 2024-09-07 2024-10-05 2024-10-11
2024-11-09 2024-11-23 2025-08-30 2025-09-13 2025-09-26 2025-10-18 2025-10-25 2025-11-15 2025-11-28""".split()
# Days with large crowds: 2023-02-12 (the Super Bowl in Glendale, Arizona) and, every
# year, New Year's Day, St. Patrick's Day, Independence Day, Halloween and New Year's Eve.
CROWD_DAYS = ["2023-02-12"] + [f"{y}-{md}" for y in range(2022, 2026) for md in ["01-01", "03-17", "07-04", "10-31", "12-31"]]

# (latitude, longitude) of the landmarks behind the km_<name> distances.
LANDMARKS = {"asu_campus": (33.4242, -111.9281), "stadium": (33.4264, -111.9325), "mill_ave": (33.4236, -111.9400),
             "town_lake": (33.4319, -111.9420)}
NEAR_STADIUM_KM = 2        # game_x_near_stadium: a home game day, within 2 km of the stadium
NEAR_CAMPUS_KM = 1.5       # session_x_near_campus: ASU in session, within 1.5 km of the campus
NEAR_MILL_AVE_KM = 1       # late_weekend_near_mill: within 1 km of Mill Avenue,
LATE_HOURS = [22, 23, 0, 1, 2]   # from 22:00 to 02:59 local time,
LATE_DAYS = [4, 5, 6]            # on a Friday, Saturday or Sunday (dow: Monday = 0)

SUNRISE_ZENITH = 90.833    # degrees: sunrise and sunset (allows for refraction and the sun's radius)
TWILIGHT_ZENITH = 96       # degrees: civil dawn and dusk
NEW_MOON = pd.Timestamp("2000-01-06 18:14", tz="UTC")  # a known new moon, the start of moon_illum's cycle
SYNODIC_MONTH_DAYS = 29.530588853                       # mean length of the lunar cycle

# =============================================================================
# Download settings
# =============================================================================
# First day of the weather and warning downloads, a week before the first call
# (2022-01-01 07:00 UTC). The 24-hour and 6-hour weather windows are full from the
# first call on. The 336-hour window of temp_anom_14d is full only from 2022-01-07
# 23:00 UTC: earlier calls get the mean of the 176 to 335 hours available.
CONTEXT_START = "2021-12-25"
# Hourly weather series requested from Open-Meteo, in wx_* column order.
WEATHER_VARIABLES = ("temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
                     "wind_speed_10m,wind_gusts_10m,cloud_cover,is_day")
HEAT_110F_C = 43.3         # heat_110F_24h: a 24-hour maximum of at least 110 F (43.3 C)

# NWS phenomenon codes behind each nws_* flag.
NWS_PHENOMENA = {"nws_heat": ["EH", "XH", "HT"],   # excessive heat, extreme heat, heat advisory
                 "nws_dust": ["DS", "DU"],         # dust storm, blowing dust
                 "nws_storm": ["SV", "TO"],        # severe thunderstorm, tornado
                 "nws_flood": ["FF", "FA", "FL"]}  # flash flood, areal flood, flood
NWS_TIME_FORMAT = "%Y%m%d%H%M"   # ISSUED and EXPIRED, in UTC

# Census ACS estimates (variable -> name). Large negative codes mark missing values.
ACS_VARIABLES = {"B01003_001E": "pop", "B19013_001E": "med_income", "B17001_001E": "pov_univ", "B17001_002E": "pov_n",
                 "B25003_001E": "tenure", "B25003_003E": "renters", "B14001_008E": "college", "B23025_003E": "labor",
                 "B23025_005E": "unemployed", "B01002_001E": "med_age"}
ACS_COLUMNS = ["pop", "med_income", "med_age", "poverty_rate", "renter_share", "student_share", "unemp_rate"]  # saved as acs_<name>
# SVI percentile ranks: overall and the four themes (saved as svi_<lower-case name>).
SVI_COLUMNS = ["RPL_THEMES", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"]

HISTORY_DAYS = 365         # offense and crash records kept from this many days before the first call
VIOLENT_OFFENSES = "ASSAULT|ROBBERY|HOMICIDE|MURDER|RAPE|SEX|WEAPON|KIDNAP|AGGRAVATED"
OFFENSE_WINDOWS_DAYS = (90, 365)
OFFENSES_EXPECTED_END = pd.Timestamp("2025-11-01", tz="UTC")  # warn when the offense records end before this
CRASH_CELL_DEG = 0.005     # crash cells are 0.005 degrees (about 500 m) on each side
CRASH_WINDOW_DAYS = 365

# Overpass query for the points of interest in BBOX. It is sent as written, line
# breaks and indentation included.
OVERPASS_QUERY = """[out:json][timeout:180];(
              node["amenity"~"bar|pub|nightclub"]({s_},{w_},{n_},{e_});
              node["shop"~"alcohol|convenience"]({s_},{w_},{n_},{e_});
              node["amenity"~"school|college|university"]({s_},{w_},{n_},{e_}); way["amenity"~"school|college|university"]({s_},{w_},{n_},{e_});
              node["amenity"~"hospital|clinic"]({s_},{w_},{n_},{e_}); way["amenity"~"hospital|clinic"]({s_},{w_},{n_},{e_});
              node["amenity"="social_facility"]({s_},{w_},{n_},{e_});
              node["railway"~"tram_stop|station"]({s_},{w_},{n_},{e_});
              node["leisure"="park"]({s_},{w_},{n_},{e_}); way["leisure"="park"]({s_},{w_},{n_},{e_});
            );out center;"""
KM_PER_DEGREE_LAT = 110.57
KM_PER_DEGREE_LON = 111.32  # at the equator; multiplied by cos(latitude)
POI_RADIUS_KM = 0.25        # osm_n250m_<kind> counts the points within 250 m


class SkipExternal(RuntimeError):
    """Raised inside an optional source's function to record it as skipped rather than failed."""


# =============================================================================
# Helpers
# =============================================================================
def http_get(url, params=None, timeout=180, as_json=True):
    """GET ``url`` and return the parsed JSON body, or the raw bytes when ``as_json`` is false.

    Raises for HTTP error statuses. If the body is not valid JSON as sent, it is
    decoded as UTF-8 with an optional byte-order mark and parsed again: some public
    APIs send JSON that way.
    """
    import requests
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    if not as_json:
        return r.content
    try:
        return r.json()
    except ValueError:
        return json.loads(r.content.decode("utf-8-sig"))


def normalize_tract(s):
    """Census tract IDs as 11-digit FIPS strings (state, county, tract), from numbers or text.

    4013319403 and "4013319403.0" both give "04013319403". A value that is missing or
    not a number gives <NA>.
    """
    return (pd.to_numeric(s, errors="coerce").round().astype("Int64").astype("string")
            .replace("<NA>", "", regex=False).str.zfill(11))


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points given in degrees (works on arrays)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def sun_minutes(doy):
    """Return ``(sunrise, sunset, dawn, dusk)`` in minutes after local midnight, for each day of the year in ``doy``.

    Uses NOAA's approximate solar equations (equation of time and declination from the
    fractional year) at TEMPE_LAT, TEMPE_LON. Sunrise and sunset use SUNRISE_ZENITH;
    dawn and dusk use TWILIGHT_ZENITH. Local time is UTC-7.
    """
    g = 2 * np.pi / 365 * (doy - 1)   # fractional year, radians
    # Equation of time (minutes) and solar declination (radians).
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat = np.radians(TEMPE_LAT)

    def hour_angle(zenith):
        """Hour angle, in degrees, at which the sun stands at ``zenith`` degrees."""
        return np.degrees(np.arccos(np.cos(np.radians(zenith)) / (np.cos(lat) * np.cos(dec)) - np.tan(lat) * np.tan(dec)))

    # Solar noon in minutes after UTC midnight, minus 420 minutes for Arizona (UTC-7).
    noon = 720 - 4 * TEMPE_LON - eqt - 420
    return (noon - 4 * hour_angle(SUNRISE_ZENITH), noon + 4 * hour_angle(SUNRISE_ZENITH),
            noon - 4 * hour_angle(TWILIGHT_ZENITH), noon + 4 * hour_angle(TWILIGHT_ZENITH))


def trailing_counts(call_groups, call_t, evt_groups, evt_t, window, call_keys=None, evt_keys=None):
    """For each call: number of events in the same group with call_t - window <= t < call_t.

    Returns float32. Groups are compared as text, events without a time are dropped,
    and calls whose group has no events get 0. ``call_keys`` and ``evt_keys`` are
    accepted but not used.
    """
    out = np.zeros(len(call_t), dtype=np.float32)
    events = pd.DataFrame({"group": np.asarray(evt_groups).astype(str), "time": evt_t}).dropna().sort_values("time")
    event_times = {group: rows["time"].values for group, rows in events.groupby("group")}   # sorted, per group
    call_group_names = np.asarray(call_groups).astype(str)
    for group, call_rows in pd.Series(np.arange(len(call_group_names))).groupby(call_group_names).indices.items():
        times = event_times.get(group)
        if times is None:
            continue
        window_ends = call_t[call_rows]
        out[call_rows] = (np.searchsorted(times, window_ends, side="left")
                          - np.searchsorted(times, window_ends - window, side="left"))
    return out


def find_col(df, patterns):
    """The first column of ``df`` whose name matches a pattern (tried in order; regex search, any case), or None."""
    for p in patterns:
        for c in df.columns:
            if re.search(p, c, re.I):
                return c
    return None


def _failure(error):
    """Status text of a failed source: "FAILED: " and the start of the error message."""
    return f"FAILED: {str(error)[:FAILURE_MESSAGE_CHARS]}"


# =============================================================================
# 1. Calendars
# =============================================================================
def calendars(calls):
    """Calendar, daylight, moon and landmark columns, one row per row of ``calls`` (same index).

    Reads the dt, dtl, doy, mod, hour, dow, Latitude and Longitude columns and returns:
    is_holiday, days_to_holiday (to the nearest holiday, at most 30), asu_in_session (in
    a term and not on a break), asu_break, asu_days_into_term (-1 outside a term),
    asu_first2weeks, asu_finals_week (the last 7 days of a term), asu_home_game_day,
    big_crowd_day, is_daylight, is_twilight, min_from_sunset, day_length_h, moon_illum
    (lit fraction of the moon, 0 to 1), the km_<landmark> distances,
    game_x_near_stadium, session_x_near_campus and late_weekend_near_mill.
    Used by the saved models: is_holiday, asu_in_session and asu_home_game_day; the
    other columns are not used by the saved models.
    """
    cal = pd.DataFrame(index=calls.index)
    day = calls.dtl.dt.tz_localize(None).dt.normalize()   # local date, at midnight

    # Holidays. Days to the nearest one are computed on day numbers since 1970.
    holiday_dates = pd.to_datetime(FED_HOLIDAYS)
    if have("holidays"):
        import holidays as _h
        holiday_dates = pd.to_datetime(list(_h.country_holidays("US", subdiv="AZ", years=HOLIDAY_YEARS).keys()))
    cal["is_holiday"] = day.isin(holiday_dates).astype(int)
    holiday_days = np.sort(holiday_dates.values.astype("datetime64[D]").astype(np.int64))
    call_days = day.values.astype("datetime64[D]").astype(np.int64)
    after = np.searchsorted(holiday_days, call_days)
    cal["days_to_holiday"] = np.minimum(np.abs(call_days - holiday_days[np.clip(after - 1, 0, len(holiday_days) - 1)]),
                                        np.abs(holiday_days[np.clip(after, 0, len(holiday_days) - 1)] - call_days)).clip(0, MAX_DAYS_TO_HOLIDAY)

    # ASU calendar.
    in_term = np.zeros(len(day), bool)
    days_into = np.full(len(day), -1.0)
    days_to_end = np.full(len(day), -1.0)
    for start, end in ASU_TERMS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        in_this_term = ((day >= start) & (day <= end)).values
        in_term |= in_this_term
        days_into[in_this_term] = (day[in_this_term] - start).dt.days
        days_to_end[in_this_term] = (end - day[in_this_term]).dt.days
    on_break = np.zeros(len(day), bool)
    for start, end in ASU_BREAKS:
        on_break |= ((day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))).values
    cal["asu_in_session"] = (in_term & ~on_break).astype(int)
    cal["asu_break"] = on_break.astype(int)
    cal["asu_days_into_term"] = days_into
    cal["asu_first2weeks"] = ((days_into >= 0) & (days_into < 14)).astype(int)
    cal["asu_finals_week"] = ((days_to_end >= 0) & (days_to_end < 7)).astype(int)
    cal["asu_home_game_day"] = day.isin(pd.to_datetime(ASU_HOME_FOOTBALL)).astype(int)
    cal["big_crowd_day"] = day.isin(pd.to_datetime(CROWD_DAYS)).astype(int)

    # Daylight: the call's minute of the day against sunrise, sunset, dawn and dusk.
    rise, sset, dawn, dusk = sun_minutes(calls.doy.values)
    minute = calls["mod"].values
    cal["is_daylight"] = ((minute >= rise) & (minute <= sset)).astype(int)
    cal["is_twilight"] = (((minute >= dawn) & (minute < rise)) | ((minute > sset) & (minute <= dusk))).astype(int)
    cal["min_from_sunset"] = minute - sset
    cal["day_length_h"] = (sset - rise) / 60

    # Moon: days since NEW_MOON within the current cycle, then the lit fraction.
    age = ((calls.dt - NEW_MOON).dt.total_seconds() / DAY) % SYNODIC_MONTH_DAYS
    cal["moon_illum"] = (1 - np.cos(2 * np.pi * age / SYNODIC_MONTH_DAYS)) / 2

    # Landmarks: distances (NaN without coordinates) and three interactions.
    for name, (lat, lon) in LANDMARKS.items():
        cal[f"km_{name}"] = haversine_km(calls.Latitude.values, calls.Longitude.values, lat, lon)
    cal["game_x_near_stadium"] = cal.asu_home_game_day * (cal.km_stadium < NEAR_STADIUM_KM).astype(int)
    cal["session_x_near_campus"] = cal.asu_in_session * (cal.km_asu_campus < NEAR_CAMPUS_KM).astype(int)
    cal["late_weekend_near_mill"] = ((calls.hour.isin(LATE_HOURS)) & (calls.dow.isin(LATE_DAYS)) & (cal.km_mill_ave < NEAR_MILL_AVE_KM)).astype(int)
    return cal


# =============================================================================
# 2. Downloaded sources (each adds columns to ``context`` and one ``status`` entry)
# =============================================================================
def add_weather(calls, context, status):
    """Add each call's hourly weather (wx_* columns) to ``context``; returns nothing.

    Records "weather_open_meteo" in ``status``: number of hours downloaded and the
    share of calls with a temperature. Downloads Open-Meteo's ERA5 archive at TEMPE_LAT,
    TEMPE_LON from CONTEXT_START to a day or two after the last call, in GMT to match the
    UTC timestamps; each call gets the values of its UTC hour. Columns, with the wx_
    prefix: the WEATHER_VARIABLES series, temp_max_24h (maximum over the last 24 hours),
    heat_110F_24h, rain_6h (precipitation over the last 6 hours) and temp_anom_14d
    (temperature minus its mean over the last 14 days; over fewer days for the calls of
    the first week, see CONTEXT_START). Used by the saved models: wx_temperature_2m only.
    """
    try:
        weather_end = (calls.dt.max().ceil("D") + pd.Timedelta(days=1)).date().isoformat()
        payload = http_get(WEATHER_URL, params=dict(
            latitude=TEMPE_LAT, longitude=TEMPE_LON, start_date=CONTEXT_START, end_date=weather_end, timezone="GMT",
            models="era5", hourly=WEATHER_VARIABLES))
        hourly = pd.DataFrame(payload["hourly"])
        hourly["time"] = pd.to_datetime(hourly["time"], utc=True)
        hourly = hourly.sort_values("time")
        hourly["temp_max_24h"] = hourly.temperature_2m.rolling(24, min_periods=1).max()
        hourly["heat_110F_24h"] = (hourly.temp_max_24h >= HEAT_110F_C).astype(int)
        hourly["rain_6h"] = hourly.precipitation.rolling(6, min_periods=1).sum()
        hourly["temp_anom_14d"] = hourly.temperature_2m - hourly.temperature_2m.rolling(24 * 14, min_periods=24).mean()
        by_call = hourly.set_index("time").reindex(pd.DatetimeIndex(calls.dt.dt.floor("h")))
        for c in by_call.columns:
            context["wx_" + c] = by_call[c].values
        status["weather_open_meteo"] = {"hours": len(hourly), "matched": float(by_call.iloc[:, 0].notna().mean())}
    except Exception as e:
        status["weather_open_meteo"] = _failure(e)


def add_nws_warnings(calls, context, status):
    """Add the nws_heat, nws_dust, nws_storm and nws_flood flags to ``context``; returns nothing.

    Records "nws_warnings_iem" in ``status``: rows downloaded and each flag's share of
    calls. A flag is 1 when a warning of its NWS_PHENOMENA group from the Phoenix
    office (PSR) was in force at the call's time, from issue (included) to expiry
    (excluded). The warnings come from the Iowa Environmental Mesonet as CSV, from
    CONTEXT_START to a day after the last call. Not used by the saved models.
    Note: the Mesonet's CSV now names its columns utc_issue, utc_expire and phenomena
    and writes times such as "2023-09-13 13:41". find_col still finds the columns, but
    NWS_TIME_FORMAT does not match those times, so every time becomes NaT and every
    flag is 0 (an active share of 0.0 in the status). Kept as in the original.
    """
    try:
        nws_end = (calls.dt.max() + pd.Timedelta(days=1)).tz_convert("UTC")
        raw = http_get(NWS_URL, as_json=False, params={
            "year1": 2021, "month1": 12, "day1": 25, "hour1": 0, "minute1": 0,   # CONTEXT_START
            "year2": int(nws_end.year), "month2": int(nws_end.month), "day2": int(nws_end.day), "hour2": int(nws_end.hour), "minute2": int(nws_end.minute),
            "wfo[]": "PSR", "accept": "csv", "limitps": "no", "timeopt": "1"}, timeout=300)
        alerts = pd.read_csv(io.BytesIO(raw))
        issued_col = find_col(alerts, [r"^ISSUED$", r"ISSUE"])
        expired_col = find_col(alerts, [r"^EXPIRED$", r"EXPIRE"])
        phenomenon_col = find_col(alerts, [r"PHENOM"])
        alerts["iss"] = pd.to_datetime(alerts[issued_col].astype(str), format=NWS_TIME_FORMAT, utc=True, errors="coerce")
        alerts["exp"] = pd.to_datetime(alerts[expired_col].astype(str), format=NWS_TIME_FORMAT, utc=True, errors="coerce")
        call_times = calls.dt.values.astype("datetime64[ns]")   # sorted, as the calls are
        for name, phenomena in NWS_PHENOMENA.items():
            matching = alerts[alerts[phenomenon_col].isin(phenomena)].dropna(subset=["iss", "exp"])
            intervals = matching[["iss", "exp"]].drop_duplicates().sort_values("iss")
            flag = np.zeros(len(calls), np.int8)
            for start, end in zip(intervals.iss.values.astype("datetime64[ns]"), intervals.exp.values.astype("datetime64[ns]")):
                lo, hi = np.searchsorted(call_times, start), np.searchsorted(call_times, end)
                flag[lo:hi] = 1
            context[name] = flag
        status["nws_warnings_iem"] = {"rows": len(alerts), "active_share": {k: float(context[k].mean()) for k in NWS_PHENOMENA}}
    except Exception as e:
        status["nws_warnings_iem"] = _failure(e)


def add_census_acs(context, status, tracts, use_unused_external):
    """Add Census ACS 5-year 2022 estimates of each call's tract (acs_* columns) to ``context``; returns nothing.

    Records "census_acs" in ``status``. Optional: skipped unless
    ``use_unused_external`` is true. Not used by the saved models. ``tracts`` holds each
    call's 11-digit tract ID (normalize_tract); the estimates cover Maricopa County.
    Note: ``acs.pop`` below is the DataFrame.pop method, not the "pop" column, so the
    student_share line raises TypeError. When enabled, this source therefore always
    ends as "FAILED: ..." without adding columns. The line is kept as in the original.
    """
    try:
        if not use_unused_external:
            raise SkipExternal("SKIPPED: ACS is not used by the final model manifests")
        rows = http_get(ACS_URL, params={"get": ",".join(ACS_VARIABLES), "for": "tract:*",
                        "in": "state:04 county:013"})   # 04 = Arizona, 013 = Maricopa County
        acs = pd.DataFrame(rows[1:], columns=rows[0]).rename(columns=ACS_VARIABLES)
        for c in ACS_VARIABLES.values():
            acs[c] = pd.to_numeric(acs[c], errors="coerce").where(lambda s: s > -1e8)
        acs["tract"] = acs.state + acs.county + acs.tract
        acs["poverty_rate"] = acs.pov_n / acs.pov_univ
        acs["renter_share"] = acs.renters / acs.tenure
        acs["student_share"] = acs.college / acs.pop
        acs["unemp_rate"] = acs.unemployed / acs.labor
        by_call = acs.set_index("tract")[ACS_COLUMNS]
        by_call = by_call.reindex(tracts.values)
        for c in by_call.columns:
            context["acs_" + c] = by_call[c].values
        status["census_acs"] = {"tracts": len(acs), "matched": float(by_call.iloc[:, 0].notna().mean())}
    except SkipExternal as e:
        status["census_acs"] = str(e)
    except Exception as e:
        status["census_acs"] = _failure(e)


def add_cdc_svi(context, status, tracts, use_unused_external):
    """Add the CDC/ATSDR Social Vulnerability Index 2022 ranks of each call's tract (svi_* columns) to ``context``; returns nothing.

    Records "cdc_svi" in ``status``: "matched", the share of calls with a value in the
    first of SVI_COLUMNS in the file (RPL_THEMES); a call whose tract is not in the
    file, or has no value or -999 there, counts as unmatched. Optional: skipped unless
    ``use_unused_external`` is true. Not used by the saved models. ``tracts`` holds
    each call's 11-digit tract ID; the value -999 means missing.
    """
    try:
        if not use_unused_external:
            raise SkipExternal("SKIPPED: SVI is not used by the final model manifests")
        raw = http_get(SVI_URL, as_json=False, timeout=300)
        svi = pd.read_csv(io.BytesIO(raw), dtype={"FIPS": str})
        svi["FIPS"] = svi["FIPS"].str.zfill(11)
        keep = [c for c in SVI_COLUMNS if c in svi.columns]
        by_call = svi.set_index("FIPS")[keep].replace(-999, np.nan).reindex(tracts.values)
        for c in keep:
            context["svi_" + c.lower()] = by_call[c].values
        status["cdc_svi"] = {"matched": float(by_call.iloc[:, 0].notna().mean())}
    except SkipExternal as e:
        status["cdc_svi"] = str(e)
    except Exception as e:
        status["cdc_svi"] = _failure(e)


def add_tempe_offenses(calls, context, status, tracts, use_unused_external):
    """Add counts of recent Tempe offenses near each call (crime_* columns) to ``context``; returns nothing.

    Records "tempe_offenses" in ``status``: rows kept, the date and offense columns
    used, and the time range. Optional: skipped unless ``use_unused_external`` is true.
    Not used by the saved models. crime_<unit>_<kind>_<days>d counts the offenses in
    the call's beat (unit "beat") or tract ("tract"), violent ones (VIOLENT_OFFENSES) or
    all, in the 90 or 365 days before the call. Calls after the last offense record use
    the counts as of that record. If the table has a PrimaryKey column, a call whose own
    PrimaryKey appears in it gets a window ending one second earlier, to leave out its
    own record. The columns are found by name pattern (find_col), because the export's
    names are not fixed. Prints a WARNING when the records end before
    OFFENSES_EXPECTED_END.
    """
    try:
        if not use_unused_external:
            raise SkipExternal("SKIPPED: Tempe offenses are not used by the final model manifests")
        offenses = pd.read_csv(io.BytesIO(http_get(OFFENSES_CSV, as_json=False, timeout=600)), low_memory=False)
        date_col = find_col(offenses, [r"^OccurrenceDatetime$", r"Occur.*Date", r"Report.*Date", r"Date"])
        offense_col = find_col(offenses, [r"Offense.*Desc", r"Offense", r"NIBRS", r"Crime"])
        beat_col = find_col(offenses, [r"ReportBeat", r"Beat"])
        tract_col = find_col(offenses, [r"CensusTract"])
        key_col = find_col(offenses, [r"PrimaryKey"])
        offenses["t"] = pd.to_datetime(offenses[date_col], errors="coerce", utc=True)
        offenses = offenses.dropna(subset=["t"])
        offenses = offenses[(offenses.t >= calls.dt.min() - pd.Timedelta(days=HISTORY_DAYS)) & (offenses.t <= calls.dt.max())]
        offenses["tsec"] = (offenses.t - TIME_ORIGIN).dt.total_seconds()
        description = offenses[offense_col].astype(str).str.upper() if offense_col else pd.Series("", index=offenses.index)
        offenses["violent"] = description.str.contains(VIOLENT_OFFENSES)
        coverage_end = offenses.tsec.max()
        # Windows end at the call, or at the last record for later calls (stale but consistent).
        window_end = np.minimum(calls.tsec.values.astype(float), coverage_end)
        if key_col:   # leave out the call's own record: end its window 1 s earlier if the record exists
            own = set(offenses[key_col].astype(str))
            window_end = np.where(calls.PrimaryKey.isin(own), np.minimum(window_end, calls.tsec.values - 1), window_end)
        for unit, unit_col, call_units in [("beat", beat_col, calls.ReportBeat), ("tract", tract_col, tracts)]:
            if unit_col is None:
                continue
            offense_units = normalize_tract(offenses[unit_col]) if unit == "tract" else offenses[unit_col].astype("string").str.strip()
            if unit == "tract":
                offense_units = offense_units   # does nothing; kept from the original
            for kind, mask in [("violent", offenses.violent), ("all", pd.Series(True, index=offenses.index))]:
                for days in OFFENSE_WINDOWS_DAYS:
                    context[f"crime_{unit}_{kind}_{days}d"] = trailing_counts(call_units.values, window_end, offense_units[mask].values,
                                                                               offenses.tsec[mask].values, days * DAY)
        status["tempe_offenses"] = {"rows": len(offenses), "date_col": date_col, "offense_col": offense_col,
                                    "coverage": [str(offenses.t.min()), str(offenses.t.max())]}
        if offenses.t.max() < OFFENSES_EXPECTED_END:
            print("WARNING: offenses data ends", offenses.t.max(), "- later calls use counts frozen at that date")
    except SkipExternal as e:
        status["tempe_offenses"] = str(e)
    except Exception as e:
        status["tempe_offenses"] = _failure(e)


def _crash_cell(lat, lon):
    """Label "<row>_<column>" of the CRASH_CELL_DEG grid cell holding each point ("<NA>" parts when missing)."""
    return (np.round(lat / CRASH_CELL_DEG).astype("Int64").astype(str) + "_"
            + np.round(lon / CRASH_CELL_DEG).astype("Int64").astype(str))


def add_tempe_crashes(calls, context, status):
    """Add crash_cell_365d, the number of recent crashes in each call's cell, to ``context``; returns nothing.

    Records "tempe_crashes" in ``status``: rows kept and their time range.
    crash_cell_365d counts the Tempe crashes in the call's grid cell (about 500 m, see
    _crash_cell) during the 365 days that end 24 hours before the call; calls after the
    last crash record use the window that ends 24 hours before that record. Calls
    without coordinates get 0. Crash times without a time zone are read as Arizona
    time. Not used by the saved models.
    """
    try:
        crashes = pd.read_csv(io.BytesIO(http_get(CRASHES_CSV, as_json=False, timeout=600)), low_memory=False)
        date_col = find_col(crashes, [r"DateTime", r"Date"])
        lat_col = find_col(crashes, [r"^Latitude$", r"Lat"])
        lon_col = find_col(crashes, [r"^Longitude$", r"Lon"])
        crashes["t"] = pd.to_datetime(crashes[date_col], errors="coerce")
        crashes["t"] = (crashes["t"].dt.tz_localize(LOCAL_TIMEZONE, ambiguous="NaT", nonexistent="NaT")
                        if crashes["t"].dt.tz is None else crashes["t"])
        crashes = crashes.dropna(subset=["t", lat_col, lon_col])
        crashes = crashes[(crashes.t >= calls.dt.min() - pd.Timedelta(days=HISTORY_DAYS)) & (crashes.t <= calls.dt.max())]
        crashes["tsec"] = (crashes.t.dt.tz_convert("UTC") - TIME_ORIGIN).dt.total_seconds()
        crash_cells = _crash_cell(crashes[lat_col].astype(float), crashes[lon_col].astype(float))
        call_cells = _crash_cell(calls.Latitude, calls.Longitude).where(calls.has_ll == 1, "none")
        window_end = np.minimum(calls.tsec.values.astype(float), crashes.tsec.max()) - DAY   # 24 hours before the call
        context["crash_cell_365d"] = trailing_counts(call_cells.values, window_end, crash_cells.values, crashes.tsec.values,
                                                     CRASH_WINDOW_DAYS * DAY)
        status["tempe_crashes"] = {"rows": len(crashes), "coverage": [str(crashes.t.min()), str(crashes.t.max())]}
    except Exception as e:
        status["tempe_crashes"] = _failure(e)


def poi_kind(row):
    """The kind of an OpenStreetMap point from its tags: "bar", "liquor_conv", "school", "hospital", "social", "rail", "park", or None."""
    amenity, shop = str(row.get("amenity", "")), str(row.get("shop", ""))
    railway, leisure = str(row.get("railway", "")), str(row.get("leisure", ""))
    if amenity in ("bar", "pub", "nightclub"): return "bar"
    if shop in ("alcohol", "convenience"): return "liquor_conv"
    if amenity in ("school", "college", "university"): return "school"
    if amenity in ("hospital", "clinic"): return "hospital"
    if amenity == "social_facility": return "social"
    if railway in ("tram_stop", "station"): return "rail"
    if leisure == "park": return "park"
    return None


def _local_km(lat, lon):
    """Points as (x, y) in km on a flat map around Tempe, for nearest-neighbour searches."""
    return np.c_[lon * KM_PER_DEGREE_LON * np.cos(np.radians(TEMPE_LAT)), lat * KM_PER_DEGREE_LAT]


def add_openstreetmap(calls, context, status, use_unused_external):
    """Add the distance to and count of nearby OpenStreetMap points of interest (osm_* columns) to ``context``; returns nothing.

    Records "openstreetmap" in ``status``: the number of points per kind. Optional:
    skipped unless ``use_unused_external`` is true. Not used by the saved models. For
    every kind (poi_kind): osm_km_<kind> is the distance in km to the nearest point and
    osm_n250m_<kind> the number of points within POI_RADIUS_KM; calls without
    coordinates get NaN. The points are the current snapshot from the Overpass API;
    each of OVERPASS_ENDPOINTS is tried until one returns elements.
    """
    try:
        if not use_unused_external:
            raise SkipExternal("SKIPPED: OpenStreetMap POIs are not used by the final model manifests")
        from scipy.spatial import cKDTree
        s_, w_, n_, e_ = BBOX
        q = OVERPASS_QUERY.format(s_=s_, w_=w_, n_=n_, e_=e_)
        import requests
        payload = None
        for endpoint in OVERPASS_ENDPOINTS:
            try:
                r = requests.post(endpoint, data={"data": q}, timeout=240)
                r.raise_for_status()
                payload = r.json()
                if "elements" in payload:
                    break
            except Exception:
                continue
        if not payload or "elements" not in payload:
            raise RuntimeError("Overpass response did not contain elements")
        elements = payload["elements"]
        # Ways (areas) have a "center" instead of their own lat and lon.
        points = pd.DataFrame([{"lat": x.get("lat", x.get("center", {}).get("lat")), "lon": x.get("lon", x.get("center", {}).get("lon")),
                                **x.get("tags", {})} for x in elements]).dropna(subset=["lat", "lon"])
        points["kind"] = points.apply(poi_kind, axis=1)
        points = points.dropna(subset=["kind"])
        located = calls.has_ll.values == 1
        call_xy = _local_km(calls.Latitude.values[located], calls.Longitude.values[located])
        for kind, kind_points in points.groupby("kind"):
            tree = cKDTree(_local_km(kind_points.lat.values, kind_points.lon.values))
            dist, _ = tree.query(call_xy, k=1)
            nearby = np.array([len(v) for v in tree.query_ball_point(call_xy, r=POI_RADIUS_KM)])
            nearest_km = np.full(len(calls), np.nan)
            count = np.full(len(calls), np.nan)
            nearest_km[located], count[located] = dist, nearby
            context[f"osm_km_{kind}"] = nearest_km
            context[f"osm_n250m_{kind}"] = count
        status["openstreetmap"] = points.kind.value_counts().to_dict()
    except SkipExternal as e:
        status["openstreetmap"] = str(e)
    except Exception as e:
        status["openstreetmap"] = _failure(e)


# =============================================================================
# Entry point
# =============================================================================
def build(calls, fetch_external=True, use_unused_external=False):
    """Calendar and downloaded context columns for every call.

    ``calls`` is the output of call_preparation.add_call_history. Returns
    ``(context, status)``. ``context`` has one row per call, with the same index as
    ``calls``. ``status`` has one entry per step, in this order: "calendars", then
    "weather_open_meteo", "nws_warnings_iem", "census_acs", "cdc_svi",
    "tempe_offenses", "tempe_crashes" and "openstreetmap" when ``fetch_external`` is
    true, or "downloads" when it is false. ``use_unused_external`` switches on the
    optional sources (ACS, SVI, Tempe offenses and OpenStreetMap). In a SMOKE run the
    original setup cell turned the downloads off, so pass fetch_external=False then
    (the notebook does).
    """
    context = calendars(calls)
    status = {"calendars": "built in"}
    if fetch_external:
        add_weather(calls, context, status)
        add_nws_warnings(calls, context, status)
        # 11-digit tract IDs, the join key for ACS, SVI and the offense counts.
        tracts = normalize_tract(calls.CensusTractID)
        add_census_acs(context, status, tracts, use_unused_external)
        add_cdc_svi(context, status, tracts, use_unused_external)
        add_tempe_offenses(calls, context, status, tracts, use_unused_external)
        add_tempe_crashes(calls, context, status)
        add_openstreetmap(calls, context, status, use_unused_external)
    else:
        status["downloads"] = "skipped (FETCH_EXTERNAL=False)"
    return context, status

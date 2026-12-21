"""Public map and airport-weather context for Tempe calls for service.

Role in the pipeline
--------------------
The notebook (section 3) calls ``prepare(DATA, PACKAGE / "prepared")`` once. It:

1. downloads seven public files into the cache folder, skipping any already there;
2. measures how far every call location is from roads, hospitals, campuses, parks,
   water and schools (``map_*`` columns);
3. attaches the latest Phoenix airport weather observation that was 60-180 minutes
   old when the call arrived (``air_*`` columns);
4. combines those with the call type into interaction features (``ctx_*``) and two
   location-quality flags (``geo_*``);
5. writes ``features.csv.gz`` (one row per call, keyed by PrimaryKey), ``sources.json``
   (SHA-256 of every input and output) and some audit tables.

``feature_pipeline.build_matrix`` later reads ``features.csv.gz``. The trained models
depend on its column names and values, so every formula and constant below keeps the
original project's behaviour: changing one changes the features and needs retraining.

All spatial work runs locally on the downloaded files. The geospatial libraries
(pyshp, shapely, pyproj) are imported inside ``spatial`` so that the notebook can
``from utils import context_sources`` before they are installed.
"""
from pathlib import Path
import hashlib, json, os, tempfile, urllib.request
import numpy as np
import pandas as pd

# =============================================================================
# Sources
# =============================================================================
# Cache-relative file name -> public URL. The URLs are recorded in sources.json,
# so keep them character for character.
SOURCES = {
    # Census TIGER/Line 2020 shapefiles: "04" = Arizona, "04013" = Maricopa County.
    "tiger/tl_2020_04_arealm.zip": "https://www2.census.gov/geo/tiger/TIGER2020/AREALM/tl_2020_04_arealm.zip",              # area landmarks
    "tiger/tl_2020_04_pointlm.zip": "https://www2.census.gov/geo/tiger/TIGER2020/POINTLM/tl_2020_04_pointlm.zip",            # point landmarks
    "tiger/tl_2020_04_prisecroads.zip": "https://www2.census.gov/geo/tiger/TIGER2020/PRISECROADS/tl_2020_04_prisecroads.zip",  # primary and secondary roads
    "tiger/tl_2020_04013_areawater.zip": "https://www2.census.gov/geo/tiger/TIGER2020/AREAWATER/tl_2020_04013_areawater.zip",  # lakes, rivers, canals
    "tiger/tl_2020_04013_roads.zip": "https://www2.census.gov/geo/tiger/TIGER2020/ROADS/tl_2020_04013_roads.zip",            # every county road
    # NCES public school locations 2019-20, queried for the STUDY_AREA box below.
    "schools.json": "https://nces.ed.gov/opengis/rest/services/K12_School_Locations/EDGE_GEOCODE_PUBLICSCH_1920/MapServer/0/query?where=1%3D1&geometry=-112.12%2C33.25%2C-111.73%2C33.54&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=*&returnGeometry=true&outSR=4326&f=json",
    # Phoenix Sky Harbor (PHX) ASOS observations from the Iowa Environmental Mesonet,
    # 2021-12-31 to 2026-01-02 UTC: visibility, gust, wind speed, weather codes and
    # one-hour precipitation. Missing values are "M"; trace precipitation is "T".
    "phx.csv": "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=PHX&data=vsby&data=gust&data=sknt&data=wxcodes&data=p01i&year1=2021&month1=12&day1=31&year2=2026&month2=1&day2=2&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
}
DOWNLOAD_TIMEOUT_S = 150

# =============================================================================
# Map settings
# =============================================================================
WGS84 = 4326     # longitude/latitude in degrees (the downloaded data)
UTM_12N = 26912  # NAD83 / UTM zone 12N, in metres, so distances come out in metres

# Map features are kept if they touch this lon/lat box (west, south, east, north).
# It matches the schools query and extends past Tempe, so a call near the city edge
# still finds its true nearest feature.
STUDY_AREA = (-112.12, 33.25, -111.73, 33.54)

# Calls whose coordinates fall outside this box get no map_* values (geo_outside=1).
CALL_AREA_LON = (-112.05, -111.8)
CALL_AREA_LAT = (33.31, 33.48)

# TIGER feature class codes (MTFCC) that form each map layer.
MAP_LAYERS = {
    "highway": ["S1100"],                     # primary roads: interstates, limited access
    "arterial": ["S1200"],                    # secondary roads: US, state and county highways
    "ramp": ["S1630"],                        # freeway ramps
    "local_road": ["S1400"],                  # local neighbourhood roads and city streets
    "health": ["K1231"],                      # hospitals, hospices, urgent care
    "campus": ["K2540"],                      # universities and colleges
    "parks": [f"K218{i}" for i in range(10)], # K2180-K2189: parks and recreation areas of every owner type
    "water": ["H2030", "H2040", "H2041", "H3010", "H3020"],  # lake, reservoir, treatment pond, river, canal
}
# The county roads file also contains primary and secondary roads. They are taken only
# from the primary/secondary file, so each of those segments comes from one source.
PRIMARY_SECONDARY = ("S1100", "S1200")

# Layers that also get a count of features within COUNT_RADIUS_M (map_<layer>_500).
COUNTED_LAYERS = ("school", "local_road", "ramp")
COUNT_RADIUS_M = 500

# Proximity = exp(-distance / 300 m): 1.0 at the feature, 0.37 at 300 m, 0.05 at 900 m.
PROXIMITY_SCALE_M = 300

# =============================================================================
# Weather settings
# =============================================================================
# Use only observations 60-180 minutes before the call: at least an hour old, so the
# report was available when the call came in, and never more than two hours older
# than that, so a long outage in the record stays missing instead of being filled.
WEATHER_LAG = pd.Timedelta("60min")
WEATHER_WINDOW = pd.Timedelta("120min")
MIN_WEATHER_MATCH = 0.9  # fail if fewer calls than this share get an observation

# METAR present-weather codes -> 0/1 flags (air_dust, air_storm, air_rain_code).
WEATHER_CODES = {
    "dust": "DU|DS|SA|HZ",  # dust, dust storm, sand, haze
    "storm": "TS|SQ",       # thunderstorm, squall
    "rain_code": "RA|DZ",   # rain, drizzle
}

# =============================================================================
# Call fields and call-type groups
# =============================================================================
CALL_COLUMNS = ["PrimaryKey", "OccurrenceDatetime", "OccurrenceYear", "OccurrenceHour", "Latitude", "Longitude",
                "InitialCaseTypeGroup", "InitialCaseType", "HowReceived"]
TRAFFIC_GROUPS = ["Vehicle", "Traffic"]
RECREATION_GROUPS = ["Property", "Drugs/Alcohol", "Code Violation", "Assault/Homicide/Sex Related"]

# Descriptive checks written to exploration.csv (never used as features):
# (call group, feature, "near" threshold, priority). The threshold is metres for
# map_* columns and miles of visibility for air_visibility.
EXPLORATION_CHECKS = [
    ("Traffic", "map_highway", 250, 2),
    ("Vehicle", "map_highway", 250, 3),
    ("Juvenile", "map_school", 250, 2),
    ("Health and Welfare", "map_health", 1000, 2),
    ("Property", "map_campus", 500, 2),
    ("Traffic", "air_visibility", 8, 2),
]


# =============================================================================
# 1. Download
# =============================================================================
def fingerprint(path):
    """SHA-256 of a file's bytes, recorded in sources.json to identify exactly which files were used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_download(file, content):
    """Reject a response that is not the expected file, such as an HTML error page."""
    if file.endswith("zip") and not content.startswith(b"PK"):
        raise ValueError(f"{file}: response is not a zip archive")
    if file.endswith("json") and not json.loads(content).get("features"):
        raise ValueError(f"{file}: response has no features")
    if file.endswith("csv") and b"vsby" not in content[:256]:
        raise ValueError(f"{file}: response is not the expected ASOS weather table")


def download(cache):
    """Fetch every SOURCES file into ``cache``; a file that already exists is reused as it is.

    Because existing files are skipped, files obtained elsewhere (for example from an
    archive when a site is unreachable) can be placed at the same paths beforehand.
    """
    for file, url in SOURCES.items():
        dest = cache / file
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("Fetching", file, flush=True)
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            content = response.read()
        _check_download(file, content)
        # Write beside the destination, then rename into place: an interrupted run never
        # leaves a partial file that the next run would mistake for a finished download.
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(content)
        Path(f.name).replace(dest)


# =============================================================================
# 2. Map distances
# =============================================================================
def _load_map_layers(cache, project):
    """Read the TIGER shapefiles into {layer: [geometries in metres]} for MAP_LAYERS."""
    import shapefile, shapely
    from shapely.geometry import shape
    from shapely.ops import transform
    layer_of = {code: layer for layer, codes in MAP_LAYERS.items() for code in codes}
    maps = {layer: [] for layer in MAP_LAYERS}
    study_area = shapely.box(*STUDY_AREA)
    for file in SOURCES:
        if not file.endswith("zip"):
            continue
        with shapefile.Reader(str(cache / file)) as source:
            for r in source.iterShapeRecords():
                code = r.record["MTFCC"]
                if code not in layer_of:
                    continue
                if file.endswith("_roads.zip") and code in PRIMARY_SECONDARY:
                    continue
                g = shape(r.shape.__geo_interface__)
                # Test against the study area in degrees, then project what is kept to metres.
                if not g.is_empty and study_area.intersects(g):
                    maps[layer_of[code]].append(transform(project, g))
    return maps


def _load_schools(cache, project):
    """Read the NCES school locations as points in metres."""
    from shapely.geometry import Point
    schools = json.loads((cache / "schools.json").read_bytes())
    # An ArcGIS query stops at the server's record limit and sets exceededTransferLimit.
    # A truncated list would quietly make schools look farther away, so refuse it.
    if schools.get("exceededTransferLimit") or schools["spatialReference"]["wkid"] != WGS84:
        raise ValueError("Incomplete or unprojected school data")
    return [Point(*project(s["geometry"]["x"], s["geometry"]["y"])) for s in schools["features"]]


def spatial(data, cache):
    """Map features for each call, one row per row of ``data``.

    For every layer: ``map_<layer>`` = log1p(distance in metres to the nearest feature),
    stored as float32; for COUNTED_LAYERS also ``map_<layer>_500`` = number of features
    within 500 m. Calls without valid Tempe coordinates get NaN. Also writes
    map_audit.json (feature counts and distance summaries per layer).
    """
    import shapely
    from pyproj import Transformer
    project = Transformer.from_crs(WGS84, UTM_12N, always_xy=True).transform
    maps = _load_map_layers(cache, project)
    maps["school"] = _load_schools(cache, project)

    keys = ["Longitude", "Latitude"]
    valid = data.Longitude.between(*CALL_AREA_LON) & data.Latitude.between(*CALL_AREA_LAT)
    # Call coordinates are rounded to intersections, so many calls share a location.
    # Measure each distinct location once and join the results back afterwards.
    coords = data.loc[valid, keys].drop_duplicates().reset_index(drop=True)
    if not len(coords):
        raise ValueError("No local coordinates")
    x, y = project(coords.Longitude.to_numpy(), coords.Latitude.to_numpy())
    pts = shapely.points(x, y)

    audit = {}
    for layer, geoms in maps.items():
        if not geoms:
            raise ValueError("No geometry for " + layer)
        tree = shapely.STRtree(geoms)
        dist = shapely.distance(pts, tree.geometries[tree.nearest(pts)])  # metres
        # log1p tames very long distances for the models; _proximity() reverses it.
        coords["map_" + layer] = np.log1p(dist).astype("float32")
        if layer in COUNTED_LAYERS:
            near, _ = tree.query(pts, predicate="dwithin", distance=COUNT_RADIUS_M)
            coords[f"map_{layer}_{COUNT_RADIUS_M}"] = np.bincount(near, minlength=len(pts))
        audit[layer] = dict(objects=len(geoms), unique_sites=len(coords),
                            sites_within_250m=int(sum(dist <= 250)), median_m=float(np.median(dist)))
    (cache / "map_audit.json").write_text(json.dumps(audit, indent=2))
    return data[keys].merge(coords, how="left", sort=False, validate="many_to_one").drop(columns=keys)


# =============================================================================
# 3. Airport weather
# =============================================================================
def weather(data, cache):
    """Phoenix airport weather known before each call, one row per row of ``data``.

    Columns: air_visibility (miles, at most 10), air_wind and air_gust (knots; a missing
    gust takes the sustained wind), air_rain (inches in the past hour; trace = 0.001),
    the WEATHER_CODES flags, and air_rain6 (rain over the previous 6 hours, needing at
    least 4 observations). Values come from the latest observation taken 60-180 minutes
    before the call; otherwise they are NaN.
    """
    w = pd.read_csv(cache / "phx.csv", na_values=["M"])
    assert w.station.eq("PHX").all()
    w["obs"] = pd.to_datetime(w.valid, utc=True).astype("datetime64[ns, UTC]")
    w = w.sort_values("obs").drop_duplicates("obs", keep="last")  # one row per timestamp
    w["air_visibility"] = pd.to_numeric(w.vsby, errors="coerce")
    w["air_wind"] = pd.to_numeric(w.sknt, errors="coerce")
    w["air_gust"] = pd.to_numeric(w.gust, errors="coerce").fillna(w.air_wind)
    w["air_rain"] = pd.to_numeric(w.p01i.replace("T", "0.001"), errors="coerce")
    for name, pattern in WEATHER_CODES.items():
        w["air_" + name] = w.wxcodes.fillna("").str.contains(pattern).astype(float)
    w["air_rain6"] = w.rolling("6h", on="obs", min_periods=4).air_rain.sum()

    received = pd.to_datetime(data.OccurrenceDatetime, utc=True).astype("datetime64[ns, UTC]")
    a = pd.DataFrame({"cut": received - WEATHER_LAG, "row": data.index})
    cols = [c for c in w if c.startswith("air_")]
    # direction="backward" picks the latest observation at or before `cut` (call - 60 min);
    # the tolerance drops it if it is more than 120 min older than `cut`.
    m = pd.merge_asof(a.sort_values("cut"), w[["obs"] + cols], left_on="cut", right_on="obs",
                      direction="backward", tolerance=WEATHER_WINDOW).sort_values("row").reset_index(drop=True)
    assert (m.obs.isna() | (m.obs <= m.cut)).all()  # no observation from after the cut-off
    if m.obs.notna().mean() < MIN_WEATHER_MATCH:
        raise ValueError("Weather time alignment failed")
    return m[cols]


# =============================================================================
# 4. Call-type interactions
# =============================================================================
def _proximity(features, layer):
    """exp(-distance / 300 m), recovering the distance from the stored log1p value."""
    return np.exp(-np.expm1(features["map_" + layer]) / PROXIMITY_SCALE_M)


def _add_interactions(f, calls):
    """Add ctx_* and geo_* columns to ``f`` in place.

    Each ctx_* feature is zero unless the call belongs to the group the context is
    relevant to, so a tree can use, say, highway proximity for traffic calls without
    it affecting every other call type.
    """
    group = calls.InitialCaseTypeGroup
    local_time = pd.to_datetime(calls.OccurrenceDatetime, utc=True).dt.tz_convert("America/Phoenix")
    traffic = group.isin(TRAFFIC_GROUPS)
    young = group.eq("Juvenile")
    health = group.eq("Health and Welfare")
    recreation = group.isin(RECREATION_GROUPS)

    f["ctx_road"] = traffic * _proximity(f, "highway")
    f["ctx_ramp"] = traffic * _proximity(f, "ramp")
    f["ctx_visibility"] = traffic * (10 - f.air_visibility.clip(upper=10))  # 0 in clear air, 10 at zero visibility
    f["ctx_wet"] = traffic * f.air_rain6
    f["ctx_care"] = health * _proximity(f, "health")
    f["ctx_parks"] = recreation * _proximity(f, "parks")
    f["ctx_school"] = young * _proximity(f, "school")
    f["ctx_school_hours"] = (young * _proximity(f, "school") * (local_time.dt.weekday < 5)  # Mon-Fri, 07:00-16:59
                             * local_time.dt.hour.between(7, 16))
    f["ctx_night_campus"] = (recreation * _proximity(f, "campus")                          # 21:00-04:59
                             * ((local_time.dt.hour >= 21) | (local_time.dt.hour < 5)))
    f["ctx_fire_wind"] = group.eq("Fire") * f.air_gust
    f["geo_missing"] = calls[["Longitude", "Latitude"]].isna().any(axis=1).astype(int)
    # Has coordinates but no map values: the location lies outside the Tempe call area.
    f["geo_outside"] = ((f.geo_missing == 0) & f.map_school.isna()).astype(int)


# =============================================================================
# 5. Audit tables (descriptive only, never model inputs)
# =============================================================================
def _write_audits(calls, train, f, cache):
    """Write coverage.csv, exploration.csv, groups.csv and type_group.csv to ``cache``.

    exploration.csv and groups.csv read the training labels, but only to describe the
    data; nothing from them enters features.csv.gz.
    """
    # Per year: how many calls got map values, lacked coordinates, fell outside, got weather.
    coverage = pd.DataFrame({"year": calls.OccurrenceYear, "calls": 1, "map_matched": f.map_school.notna(),
                             "missing_geo": f.geo_missing, "outside": f.geo_outside,
                             "weather_matched": f.air_visibility.notna()}).groupby("year").sum()
    print(coverage.to_string(), flush=True)
    coverage.to_csv(cache / "coverage.csv")

    # For each check: does being "near" go with a higher rate of the priority? The last
    # column compares calls of the same InitialCaseType and HowReceived, so the gap is
    # not just a difference in call mix.
    sample = calls.iloc[:len(train)].join(f.drop(columns="PrimaryKey")).assign(Priority=train.Priority)
    rows = []
    for year, part in sample.groupby("OccurrenceYear"):
        for group, col, cut, label in EXPLORATION_CHECKS:
            x = part[(part.InitialCaseTypeGroup == group) & part[col].notna()].copy()
            x["hit"] = (x.Priority == label).astype(float)
            resid = x.hit - x.groupby(["InitialCaseType", "HowReceived"]).hit.transform("mean")
            near = x[col] < (cut if col.startswith("air") else np.log1p(cut))
            rows.append([year, group, col, label, int(near.sum()), len(x), x.hit[near].mean(),
                         x.hit[~near].mean(), resid[near].mean() - resid[~near].mean()])
    pd.DataFrame(rows, columns=["year", "group", "feature", "priority", "near", "total", "rate_near", "rate_other",
                                "gap_within_type_channel"]).to_csv(cache / "exploration.csv", index=False)

    group = calls.InitialCaseTypeGroup
    pd.crosstab([calls.OccurrenceYear.iloc[:len(train)], group.iloc[:len(train)]], train.Priority).to_csv(cache / "groups.csv")
    pd.crosstab(calls.InitialCaseType, group).to_csv(cache / "type_group.csv")


# =============================================================================
# Entry point
# =============================================================================
def _read_calls(data_dir):
    """Train and test calls stacked into one frame (train rows first), plus the train table."""
    train = pd.read_csv(data_dir / "train.csv", usecols=CALL_COLUMNS + ["Priority"])
    test = pd.read_csv(data_dir / "test.csv", usecols=CALL_COLUMNS)
    calls = pd.concat([train[CALL_COLUMNS], test], ignore_index=True)
    for c in ("PrimaryKey", "InitialCaseTypeGroup", "InitialCaseType", "HowReceived"):
        calls[c] = calls[c].str.strip()
    assert calls.PrimaryKey.is_unique
    return calls, train


def prepare(data_dir, cache):
    """Build the context features for every train and test call and save them in ``cache``.

    ``data_dir`` holds train.csv and test.csv; ``cache`` receives the downloads,
    features.csv.gz, sources.json and the audit tables. Returns the feature frame:
    PrimaryKey, then map_*, air_*, ctx_* and geo_* columns, in the order of the calls.
    """
    cache.mkdir(exist_ok=True, parents=True)
    download(cache)
    calls, train = _read_calls(data_dir)
    f = pd.concat([calls[["PrimaryKey"]], spatial(calls, cache), weather(calls, cache)], axis=1)
    _add_interactions(f, calls)
    assert len(f) == len(calls) and f.PrimaryKey.equals(calls.PrimaryKey)
    _write_audits(calls, train, f, cache)
    f.to_csv(cache / "features.csv.gz", index=False, float_format="%.7g")
    # The notebook compares "features" with features.csv.gz to decide whether this
    # preparation can be skipped on the next run.
    record = dict(inputs={name: fingerprint(data_dir / name) for name in ("train.csv", "test.csv")},
                  sources={k: dict(url=v, sha256=fingerprint(cache / k)) for k, v in SOURCES.items()},
                  features=fingerprint(cache / "features.csv.gz"))
    (cache / "sources.json").write_text(json.dumps(record, indent=2))
    return f


if __name__ == "__main__":
    # Command-line entry point kept from the original project: `python utils/context_sources.py`
    # builds the same files in external_12/ (git-ignored). The notebook does not use it; it
    # calls prepare(DATA, PACKAGE / "prepared") directly.
    root = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    raw = root / "data"
    if not (raw / "train.csv").exists():
        raw = root.parent / "2026-data-4-good-analytics-competition"
    prepare(raw, root / "external_12")

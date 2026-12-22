"""Tract-level public context: traffic crashes, overdose EMS incidents, trees and parks.

Role in the pipeline
--------------------
When the notebook rebuilds its prepared files (RUN_PREPARATION), section 4 calls
``build(PACKAGE)`` once. The notebook's settings set AUDIT_DOWNLOAD_CACHE to
PACKAGE/downloads unless it is already set, so the downloads are normally kept in that
folder. ``build``:

1. downloads the public sources into the download cache, skipping any file already
   there, and records each file's URL and SHA-256: Tempe crash records, Tempe Fire
   Medical opioid-overdose incidents, the 2020 census tracts and area landmarks of
   Arizona, and the Tempe/Guadalupe tree inventory (fetched page by page);
2. keeps the census tracts of Maricopa County and finds, for each one, its land area,
   the share of it covered by parks and the number of inventoried trees inside it;
3. dates the crashes of 2020-2025, places each one in a tract and flags crashes with
   injuries and crashes at night;
4. dates the overdose incidents of 2020-2025. They are located only by H3 hexagon, so
   each hexagon is shared among the tracts it overlaps, in proportion to area;
5. writes these arrays to prepared/public_context_features.npz (listed in ``build``).

``feature_pipeline._public_context_features`` reads that file and links it to each call
through the call's CensusTractID. The saved models use what it computes from the EMS,
tree, park and land arrays: lagged EMS counts (for the call's tract, weighted by hexagon
overlap, and city-wide), tree density, park share and land area. It also computes lagged
crash counts and rates, which no saved model uses. These features depend on the exact
values written here, so every formula and constant below keeps the behaviour of the
original notebook cell.

No competition rows or labels are read: every input is a public download. The
geospatial libraries (pyshp, shapely 2 and h3 4) are imported inside the functions that
use them, so the notebook can ``from utils import tract_context`` before they are
installed.
"""
from pathlib import Path
import hashlib, json, os, tempfile, urllib.request
import numpy as np
import pandas as pd

# =============================================================================
# Sources
# =============================================================================
# Cache file name -> public URL, fetched in this order. The file names and URLs are
# recorded in the "sources" entry of the output, so keep them character for character.
SOURCES = {
    # Tempe traffic crash records, one row per crash (Incidentid); DateTime is in UTC.
    "cr.csv": "https://data.tempe.gov/api/download/v1/items/0c333bd164d64d62aa0ee6f99b1ccf82/csv?layers=0",
    # Tempe Fire Medical opioid-overdose incidents, one row per patient. Each record is
    # dated by day and located only by H3 hexagon (columns h3_07 and h3_08).
    "ems.csv": "https://data.tempe.gov/api/download/v1/items/5c074987d75b4a67853e08ab5eed765e/csv?layers=2",
    # Census TIGER/Line 2020 shapefiles for Arizona (state code 04).
    "tract.zip": "https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_04_tract.zip",   # census tracts
    "land.zip": "https://www2.census.gov/geo/tiger/TIGER2020/AREALM/tl_2020_04_arealm.zip",  # area landmarks
}
# Tempe/Guadalupe tree inventory (2021) from an ArcGIS feature service: each tree's
# OBJECTID and lon/lat point, requested one page at a time and cached as trees<n>.json.
TREE_PAGE_URL = "https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/TempeGuadalupe_CanopyCover2019_TreeInv_2021_Tempe_iTreeResults_TempeAZOct_2021_1/FeatureServer/0/query?where=1%3D1&outFields=OBJECTID&outSR=4326&f=json&resultOffset={offset}&orderByFields=OBJECTID"
TREE_PAGE_SIZE = 2000   # trees per page (the service returns at most this many per request)
MAX_TREE_PAGES = 100    # page limit, 200,000 trees; the 2021 inventory fills 14 pages
DOWNLOAD_TIMEOUT_S = 180

# =============================================================================
# Settings
# =============================================================================
COUNTY_FIPS = "013"         # Maricopa County, which contains Tempe (TIGER field COUNTYFP)
PARK_CLASS_PREFIX = "K218"  # TIGER feature classes K2180-K2189: parks, forests and recreation areas
LOCAL_TIMEZONE = "America/Phoenix"  # UTC-7 all year (no daylight saving time)

# Crash and EMS records dated in these years (local time, inclusive) are kept. The calls
# run from 2022 to 2025, and feature_pipeline looks back at most 395 days from a call
# (a 365-day window ending 31 days before it), so these years cover every window.
RECORD_YEARS = (2020, 2025)
# Record dates are stored as whole days since this date; feature_pipeline.DAY_ZERO must match.
DAY_ZERO = pd.Timestamp("2010-01-01")
# A crash counts as "at night" from 20:00 to 05:59 local time.
NIGHT_START_HOUR = 20
NIGHT_END_HOUR = 6

# Sanity minimums: fewer records means that a download was cut short or a source changed.
MIN_TREES = 26000       # at least this many trees (the 2021 inventory has 26,264)
MIN_EMS_RECORDS = 3000  # more than this many EMS incidents dated 2020-2025
MIN_CRASHES = 18000     # more than this many crashes dated 2020-2025


# =============================================================================
# 1. Download
# =============================================================================
# The temporary download folder (a TemporaryDirectory) of the last build that had no
# cache folder, or None. Holding it here keeps its files on disk until the next such
# build replaces it or Python exits, as the original cell did by keeping it in the
# notebook variable ``temp``. This check keeps the current value when the module is
# reloaded with importlib.reload (the notebook reloads its utils modules before using them).
if "_temporary_folder" not in globals():
    _temporary_folder = None


def _cache_folder(download_cache):
    """Return the folder that keeps the downloaded files.

    The folder is, in this order of preference: ``download_cache``; the folder named by
    the AUDIT_DOWNLOAD_CACHE environment variable, if it is set and not empty; or a new
    temporary folder. A named folder is created, with its parents, if it does not exist.
    A temporary folder is kept in ``_temporary_folder``, and the one it replaces is deleted.
    """
    global _temporary_folder
    if download_cache is not None:
        folder = Path(download_cache)
    elif os.getenv("AUDIT_DOWNLOAD_CACHE"):
        folder = Path(os.environ["AUDIT_DOWNLOAD_CACHE"])
    else:
        _temporary_folder = tempfile.TemporaryDirectory()
        return Path(_temporary_folder.name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _fetch(cache, name, url):
    """Return {"url": url, "sha256": <hash of the file>} for ``name``, downloading it into ``cache`` if missing.

    A file that already exists is used as it is, so files obtained elsewhere can be put in
    the cache beforehand. For land.zip, the AREALM_FILE environment variable, if it is set
    and not empty, names the file to use (or to download to) instead of cache/land.zip.
    """
    file = Path(os.environ["AREALM_FILE"]) if name == "land.zip" and os.getenv("AREALM_FILE") else cache / name
    if not file.exists():
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            content = response.read()
        if name.endswith(".json"):
            # Raises unless the reply is JSON with a "features" entry, so an ArcGIS error
            # reply ({"error": ...}) is never saved as a tree page.
            json.loads(content)["features"]
        file.write_bytes(content)
    return dict(url=url, sha256=hashlib.sha256(file.read_bytes()).hexdigest())


# =============================================================================
# 2. Census tracts
# =============================================================================
def _read_tracts(cache):
    """Return (records, codes, polygons) for the 2020 census tracts of Maricopa County, in file order.

    ``records`` are the shapefile rows; ``codes`` are the tract GEOIDs as integers (for
    example "04013319403" -> 4013319403, the form of the calls' CensusTractID);
    ``polygons`` is an object array of shapely polygons in lon/lat degrees.
    """
    import shapefile
    from shapely.geometry import shape
    reader = shapefile.Reader(str(cache / "tract.zip"))
    records = [r for r in reader.iterShapeRecords() if r.record[1] == COUNTY_FIPS]  # field 1: COUNTYFP
    codes = np.array([int(r.record[3]) for r in records])                         # field 3: GEOID
    polygons = np.array([shape(r.shape.__geo_interface__) for r in records])
    return records, codes, polygons


def _locate(points, polygons, codes, empty=-1):
    """Return the code of the tract that contains each [lon, lat] point, or ``empty`` for a point in no tract."""
    import shapely as sh
    out = np.full(len(points), empty, dtype=codes.dtype)
    point_index, tract_index = sh.STRtree(polygons).query(sh.points(points), predicate="within")
    out[point_index] = codes[tract_index]
    return out


def _count_inside(points, polygons, codes):
    """Return the number of [lon, lat] points inside each tract, in the order of ``codes``."""
    # Points in no tract (-1) are dropped by the reindex; a tract without points gets 0.
    return pd.Series(_locate(points, polygons, codes)).value_counts().reindex(codes, fill_value=0).to_numpy()


# =============================================================================
# 3. Trees
# =============================================================================
def _read_features(path):
    """Return the "features" list of an ArcGIS JSON reply saved at ``path``."""
    return json.loads(path.read_text(encoding="utf8"))["features"]


def _read_tree_records(cache):
    """Return (records, fingerprints) for the tree inventory, fetched page by page.

    ``records`` holds one ArcGIS feature per tree, {"attributes": {"OBJECTID": id},
    "geometry": {"x": lon, "y": lat}}; ``fingerprints`` maps each page file
    (trees0.json, trees1.json, ...) to its URL and SHA-256.
    """
    records, fingerprints = [], {}
    for page_number in range(MAX_TREE_PAGES):
        name = f"trees{page_number}.json"
        fingerprints[name] = _fetch(cache, name, TREE_PAGE_URL.format(offset=page_number * TREE_PAGE_SIZE))
        page = _read_features(cache / name)
        records.extend(page)
        # The pages are ordered by OBJECTID, and only the last one is short.
        if len(page) < TREE_PAGE_SIZE:
            break
    return records, fingerprints


def _lon_lat(features):
    """Return an (n, 2) array of [lon, lat] for the ArcGIS point features that have a geometry."""
    return np.array([[r["geometry"]["x"], r["geometry"]["y"]] for r in features if r.get("geometry")])


# =============================================================================
# 4. Parks
# =============================================================================
def _park_share(cache, polygons):
    """Return the share of each tract covered by parks (0 to 1), in the order of ``polygons``.

    Parks are the TIGER area landmarks whose feature class starts with PARK_CLASS_PREFIX.
    Areas are measured in square degrees. Within one tract the distortion this causes is
    nearly uniform, so the ratio is close to the share of the true area.
    """
    import shapefile
    import shapely as sh
    from shapely.geometry import shape
    # AREALM_FILE, when set, replaces cache/land.zip (see _fetch). Unlike in _fetch, an
    # empty value is not ignored here: it reaches the reader, which raises
    # ShapefileException. Both rules are kept from the original cell.
    landmarks = shapefile.Reader(os.getenv("AREALM_FILE", str(cache / "land.zip")))
    parks = [shape(r.shape.__geo_interface__) for r in landmarks.iterShapeRecords()
             if r.record["MTFCC"].startswith(PARK_CLASS_PREFIX)]
    # Repair invalid shapes and merge all parks into one geometry, so ground covered by
    # two overlapping parks is counted once.
    park = sh.union_all(sh.make_valid(parks))
    return sh.area(sh.intersection(sh.make_valid(polygons), park)) / sh.area(polygons)


# =============================================================================
# 5. Crash and EMS records
# =============================================================================
def _local_time(column):
    """Return the UTC date strings in ``column`` as Phoenix local timestamps without a time zone."""
    return pd.to_datetime(column, utc=True).dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)


def _day_number(times):
    """Return the whole days since DAY_ZERO of each timestamp, as an int numpy array."""
    return (times - DAY_ZERO).dt.days.to_numpy(dtype=int)


def _read_crashes(cache):
    """Return (crashes, times, injuries) for the crashes dated 2020-2025 (local time).

    ``crashes`` keeps the first row of each Incidentid, ``times`` holds their local times
    and ``injuries`` their Totalinjuries count (NaN where blank or not a number).
    Not used by the saved models (see ``build``).
    """
    crashes = pd.read_csv(cache / "cr.csv", low_memory=False).drop_duplicates("Incidentid")
    times = _local_time(crashes.DateTime)
    crashes = crashes[times.dt.year.between(*RECORD_YEARS)]
    times = times.loc[crashes.index]
    injuries = pd.to_numeric(crashes.Totalinjuries, errors="coerce")
    return crashes, times, injuries


def _read_ems(cache):
    """Return the opioid-overdose EMS records dated 2020-2025 (local time), one row per IncidentNumber.

    The source has one row per patient; the first row of each incident is kept.
    """
    ems = pd.read_csv(cache / "ems.csv").drop_duplicates("IncidentNumber")
    return ems[_local_time(ems.IncidentDate).dt.year.between(*RECORD_YEARS)]


# =============================================================================
# 6. EMS hexagons
# =============================================================================
def _hexagon_overlaps(ems, polygons):
    """Return (cell, overlap_cell, overlap_index, weight), which share each EMS record among tracts.

    A record is located only by its H3 hexagon (column h3_08: resolution 8, about 0.74 km2
    on average), so it cannot be placed in a single tract. Instead each hexagon is shared
    among the tracts it overlaps. This approximates each tract's exposure without
    inferring where any one incident happened:

    - cell: for each record, the index of its hexagon in the sorted list of distinct hexagons;
    - overlap_cell, overlap_index: one entry per (hexagon, tract) pair that intersect, giving
      the hexagon's index and the tract's index in ``polygons``;
    - weight: for each pair, the share of the hexagon's area that lies in the tract.
    """
    import h3
    import shapely as sh
    cells, cell = np.unique(ems.h3_08, return_inverse=True)
    # h3 lists each hexagon's corners as (lat, lon); shapely wants (x, y) = (lon, lat).
    hexagons = np.array([sh.Polygon([(x, y) for y, x in h3.cell_to_boundary(c)]) for c in cells])
    overlap_cell, overlap_index = sh.STRtree(polygons).query(hexagons, predicate="intersects")
    weight = sh.area(sh.intersection(hexagons[overlap_cell], polygons[overlap_index])) / sh.area(hexagons[overlap_cell])
    return cell, overlap_cell, overlap_index, weight


# =============================================================================
# Entry point
# =============================================================================
def build(root, download_cache=None):
    """Download the public sources and write root/prepared/public_context_features.npz.

    ``root`` is the project folder as a pathlib.Path; root/prepared must already exist.
    ``download_cache`` is the folder that keeps the downloads. When it is None, the
    AUDIT_DOWNLOAD_CACHE environment variable names the folder if it is set and not
    empty; otherwise a temporary folder is used, which stays on disk until a later build
    makes another one or Python exits. A named folder is created if it does not exist.

    Returns a summary dict: trees (tree records), tree_points (those with a point),
    max_tree_id (the largest OBJECTID), tracts, crashes and ems_records (the numbers
    kept), and path (the .npz file written).
    """
    # Not used: the original cell looked up the competition data folder here, but this
    # step reads no competition rows or labels.
    raw = root / "data"
    if not (raw / "train.csv").exists():
        raw = root.parent / "2026-data-4-good-analytics-competition"

    cache = _cache_folder(download_cache)
    fingerprints = {name: _fetch(cache, name, url) for name, url in SOURCES.items()}
    # As in the original cell, a missing geospatial package stops the run here: after the
    # four downloads, before any downloaded file is parsed or any tree page is fetched.
    import shapefile, shapely, h3  # noqa: F401  (the helpers import what they use)

    tract_records, codes, polygons = _read_tracts(cache)

    tree_records, tree_fingerprints = _read_tree_records(cache)
    fingerprints.update(tree_fingerprints)
    # A repeated OBJECTID would mean overlapping pages, for example if the inventory
    # changed while it was being fetched.
    assert len(tree_records) == len({r["attributes"]["OBJECTID"] for r in tree_records})
    tree_points = _lon_lat(tree_records)
    max_tree_id = max(r["attributes"]["OBJECTID"] for r in tree_records)

    land_km2 = np.array([int(r.record["ALAND"]) for r in tract_records]) / 1e6  # ALAND is in m2
    park_share = _park_share(cache, polygons)

    crashes, crash_times, injuries = _read_crashes(cache)
    ems = _read_ems(cache)
    cell, overlap_cell, overlap_index, weight = _hexagon_overlaps(ems, polygons)

    assert len(tree_records) >= MIN_TREES and len(ems) > MIN_EMS_RECORDS and len(crashes) > MIN_CRASHES

    path = root / "prepared" / "public_context_features.npz"
    np.savez_compressed(
        path,
        sources=json.dumps(fingerprints),  # file name -> {"url", "sha256"} of every input, in fetch order
        # One value per tract, in shapefile order. feature_pipeline gives NaN tract
        # features to a call whose tract is not listed here or has no land.
        tract=codes,                       # GEOID as an integer, matched to the calls' CensusTractID
        land=land_km2,                     # land area in km2 (feeds land_km2 and tree_density)
        parks=park_share,                  # share covered by parks (feeds land_park_share)
        trees=_count_inside(tree_points, polygons, codes),  # inventoried trees inside (feeds tree_density)
        # One value per crash. Not used by the saved models: feature_pipeline turns these
        # into the crash_* columns, which none of the saved recipes selects.
        crash_day=_day_number(crash_times),
        crash_tract=_locate(crashes[["Longitude", "Latitude"]].to_numpy(), polygons, codes),  # -1: in no tract
        injury=injuries.gt(0).where(injuries.notna()).astype(float).to_numpy(),  # 1 injured, 0 not, NaN unknown
        night=((crash_times.dt.hour >= NIGHT_START_HOUR) | (crash_times.dt.hour < NIGHT_END_HOUR)).to_numpy(),
        # One value per EMS record (feeds the ems_* columns; ems_city30 uses only the days).
        ems_day=_day_number(_local_time(ems.IncidentDate)),
        cell=cell.ravel(),                 # index of the record's hexagon
        # One value per overlapping (hexagon, tract) pair.
        overlap_cell=overlap_cell,         # index of the hexagon
        overlap_tract=codes[overlap_index],  # GEOID of the tract
        weight=weight,                     # share of the hexagon's area inside the tract
    )
    return dict(trees=len(tree_records), tree_points=len(tree_points), max_tree_id=max_tree_id,
                tracts=len(codes), crashes=len(crashes), ems_records=len(ems), path=path)

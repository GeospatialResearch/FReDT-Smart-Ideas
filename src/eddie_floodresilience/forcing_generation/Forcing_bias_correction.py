# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 20:51:09 2026

@author: mng42
"""

"""
barra_bias_correction_pipeline.py
=================================

One script for the whole BARRA-R2 rainfall correction workflow
(first set up for Mataura). It replaces these separate scripts:

    Cut_Barra_to_mataura_001.py                      -> STEP 1
    filter_out_gauges_that_have_no_values.py         -> STEP 2
    Mataura_gauge_filter_with_pixel_selection_002.py -> STEP 2
    using_xclim_to_correct_bias_001.py               -> STEP 3
    HIRDS_005.py                                     -> STEP 4 and STEP 5

The steps
---------
STEP 1  Download BARRA-R2 for the box (6 variables, one file per month)
        from NCI THREDDS (public, no login). BARRA_SOURCE chooses how:
        only the box ("download_clip"), whole files then clip
        ("download_full"), or your own files on disk ("local").
        Times are floored to the hour; precip is converted to mm/h.

STEP 2  Pick the rain gauges.
        - read the gauge CSV (NZ local time -> UTC)
        - drop gauges with no data in the period, and any you exclude
        - keep only gauges in the shapefile and inside the box
        - keep ONE gauge per BARRA pixel (the one closest to the pixel centre)

STEP 3  EQM bias correction with the gauges.
        - at each gauge: train Empirical Quantile Mapping (xsdba)
          gauge vs. BARRA pixel, and get bias = corrected - BARRA (mm/h)
        - every hour: krige the gauge biases onto the BARRA grid
          (Ordinary Kriging, gaussian) and add them to BARRA
        - negative rain is set to 0

STEP 4  HIRDS upper-tail correction.
        - median annual maximum hourly rain per pixel (from STEP 3)
        - HIRDS 1-h depth for the chosen ARI (2-yr ~ median annual max),
          sampled on the BARRA grid (nearest)
        - ratio = HIRDS / median annual max
        - hours with rain >= median annual max are multiplied by the ratio

STEP 5  Write wflow forcing: era5_hourly_YYYYMM.nc
        (pet, precip, temp, kin, kout, press_msl), precip = STEP 4 result.

Outputs (in WORK_DIR)
---------------------
    0_barra_raw/<var>/*.nc              whole BARRA files ("download_full" only)
    1_barra_clipped/barra_YYYYMM.nc     raw BARRA in the box (precip mm/h)
    2_gauges/gauges_one_per_pixel.geojson
    2_gauges/observed_rain_utc.csv      gauge rain used, on the BARRA hours
    3_eqm/precip_eqm.nc                 rain after STEP 3 (mm/h)
    3_eqm/gauge_bias.csv                EQM bias at each gauge (mm/h)
    4_hirds/precip_eqm_hirds.nc         rain after STEP 4 (mm/h)
    4_hirds/hirds_ratio.nc              ratio map, for checking
    5_forcing/era5_hourly_YYYYMM.nc     final wflow forcing
    check_totals_at_gauges.csv          observed vs raw vs corrected totals

Each step saves its result. If the file already exists the step is skipped,
so you can re-run from any step: delete that step's output (or set
OVERWRITE = True) and run again.

How to run
----------
    pip install xarray netCDF4 numpy pandas geopandas pyproj xsdba pykrige
    python barra_bias_correction_pipeline.py

Changes from the original scripts
---------------------------------
- Kriging: if some gauges are missing in an hour, the original skipped
  that hour and left it as 0 rain. Here those hours are kriged with the
  gauges that do have data (or BARRA is kept if none do).
- Kriging: if all gauge biases are the same, the original kept BARRA
  without the bias. Here that common bias is added.
- HIRDS: ocean / no-HIRDS pixels get ratio 1 (the original gave NaN there).
- HIRDS is sampled at the exact BARRA pixel centres (nearest), so no
  rioxarray reprojection or flipping is needed.
"""

import os
import time

import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# SETTINGS - edit these
# =============================================================================

WORK_DIR = r"D:\Rainfall_example\Mataura"   # all outputs go here
START, END = "2018-01", "2020-05"                         # months, both included

# Box (degrees). Same box as Cut_Barra_to_mataura_001.py
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 166.20862, -47.53261, 171.33578, -44.70480

# Where BARRA-R2 comes from (STEP 1):
#   "download_clip" - read ONLY the box from NCI THREDDS (OPeNDAP). Small, fast.
#   "download_full" - download the whole original files (whole AUS-11 domain,
#                     several GB each) into WORK_DIR/0_barra_raw, then clip.
#   "local"         - use raw files you already have in LOCAL_BARRA_DIRS.
BARRA_SOURCE = "download_clip"
LOCAL_BARRA_DIRS = [r"H:\Barra"]  # only used when BARRA_SOURCE = "local"

# Gauges
RAIN_CSV = r"H:\Julia\mataura_folder_002\Observed_data\Mataura\rainfall data\rainfall_data_002.csv"
TIME_COLUMN = "Time"              # NZ local time, day first
OBS_TIMEZONE = "Pacific/Auckland"
GAUGE_FILE = (r"H:\Julia\mataura_folder_002\Observed_data\Mataura"
              r"\mataura_rainfall_stations_with_full_values_002.shp")
GAUGE_NAME_COLUMN = "Site"        # must match the CSV column names
EXCLUDE_GAUGES = ["Scotts Gap at Scotts Gap"]   # removed after plot checks

# Time matching: a gauge value at UTC time T is compared with the BARRA hour
# that starts at T (same as your +30 min shift onto BARRA's hh:30 stamps).
# Set to -1 if gauge values are totals for the hour ENDING at T.
OBS_SHIFT_HOURS = 0

# EQM (xsdba)
EQM_NQUANTILES = 10_000_000       # as in your script (~ every value used)
EQM_KIND = "*"                    # multiplicative, for rain

# HIRDS
HIRDS_FILE = r"H:\HIRDS\hirds_1hr.nc"
HIRDS_VARIABLE = "depth"
HIRDS_ARI = 2                     # years; 2-yr ARI ~ median annual maximum
HIRDS_CRS = "EPSG:27200"          # NZMG, as in HIRDS_005.py

OVERWRITE = False                 # True = redo every step


# =============================================================================
# FIXED SETTINGS - normally no need to change
# =============================================================================

SERVER = "https://thredds.nci.org.au/thredds"
DATASET = "ob53/output/reanalysis/AUS-11/BOM/ERA5/historical/hres/BARRA-R2/v1/1hr"
VERSIONS = ["latest", "v20231001"]

# BARRA name -> (wflow name, multiply by)
VARIABLES = {
    "pr":         ("precip",    3600.0),   # kg m-2 s-1 -> mm/h
    "evspsblpot": ("pet",       1.0),
    "tas":        ("temp",      1.0),
    "rsds":       ("kin",       1.0),
    "rlus":       ("kout",      1.0),
    "psl":        ("press_msl", 1.0),
}
FORCING_ORDER = ["pet", "precip", "temp", "kin", "kout", "press_msl"]


# =============================================================================
# SMALL HELPERS
# =============================================================================

def months():
    """Return the list of months to process as 'YYYYMM' strings."""
    return [p.strftime("%Y%m") for p in pd.period_range(START, END, freq="M")]


def out_path(*parts):
    """Join a path inside WORK_DIR and make sure its folder exists."""
    path = os.path.join(WORK_DIR, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def need(path):
    """True if a step must run: its output is missing or OVERWRITE is on."""
    return OVERWRITE or not os.path.exists(path)


def save_netcdf(ds, path):
    """
    Save a Dataset as compressed float32 NetCDF.

    Writes '<path>.part' first and renames at the end, so an interrupted
    run never leaves a broken file with the final name.
    """
    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32",
               "_FillValue": np.float32(np.nan)} for v in ds.data_vars}
    enc["time"] = {"units": "days since 1950-01-01",
                   "calendar": "proleptic_gregorian", "dtype": "float64"}
    ds.to_netcdf(path + ".part", encoding=enc)
    os.replace(path + ".part", path)


def hourly_axis(yyyymm):
    """Exact hourly times 00:00 ... 23:00 (UTC) for every day of a month."""
    t0 = pd.Timestamp(f"{yyyymm[:4]}-{yyyymm[4:]}-01")
    return pd.date_range(t0, t0 + pd.offsets.MonthBegin(1), freq="h", inclusive="left")


# =============================================================================
# STEP 1 - BARRA in the box
# =============================================================================

def barra_filename(var, yyyymm):
    """Official BARRA-R2 file name for one variable and month."""
    return f"{var}_AUS-11_ERA5_historical_hres_BOM_BARRA-R2_v1_1hr_{yyyymm}-{yyyymm}.nc"


def barra_url(var, yyyymm, version, service):
    """
    URL of one BARRA-R2 file on NCI THREDDS.

    service = "dodsC"      -> OPeNDAP (read part of the file, used for clipping)
    service = "fileServer" -> plain download of the whole file
    """
    return f"{SERVER}/{service}/{DATASET}/{var}/{version}/{barra_filename(var, yyyymm)}"


def with_retries(action, var, yyyymm, retries=4):
    """
    Try ``action(version)`` for each version folder on the server, retrying
    network errors with a growing wait. A 'not found' error moves on to the
    next version folder. Raises RuntimeError if everything fails.
    """
    last_error = None
    for version in VERSIONS:
        for attempt in range(retries):
            try:
                return action(version)
            except Exception as error:
                last_error = error
                if "404" in str(error) or "not found" in str(error).lower():
                    break
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not get {var} {yyyymm} from NCI: {last_error}")


def download_full_file(var, yyyymm):
    """
    Download one whole BARRA-R2 file into WORK_DIR/0_barra_raw/<var>/.
    Skips it if already there. Returns the local path.
    """
    import urllib.request

    path = out_path("0_barra_raw", var, barra_filename(var, yyyymm))
    if os.path.exists(path):
        return path

    def fetch(version):
        url = barra_url(var, yyyymm, version, "fileServer")
        print(f"        downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
        return path

    return with_retries(fetch, var, yyyymm)


def read_barra(var, yyyymm):
    """
    Read one BARRA variable for one month, clipped to the box.

    Where the data come from depends on BARRA_SOURCE:
      "download_clip" - only the box is read from NCI THREDDS (OPeNDAP)
      "download_full" - whole file downloaded to 0_barra_raw, then clipped
      "local"         - file read from LOCAL_BARRA_DIRS

    Returns
    -------
    xarray.DataArray  (time, lat, lon), loaded in memory, original units.
    """
    def clip_file(path_or_url, **kwargs):
        with xr.open_dataset(path_or_url, **kwargs) as ds:
            return ds[var].sel(lat=slice(LAT_MIN, LAT_MAX),
                               lon=slice(LON_MIN, LON_MAX)).load()

    if BARRA_SOURCE == "download_clip":
        return with_retries(
            lambda v: clip_file(barra_url(var, yyyymm, v, "dodsC"), engine="netcdf4"),
            var, yyyymm)

    if BARRA_SOURCE == "download_full":
        return clip_file(download_full_file(var, yyyymm))

    if BARRA_SOURCE == "local":
        name = barra_filename(var, yyyymm)
        for folder in LOCAL_BARRA_DIRS:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return clip_file(path)
        raise FileNotFoundError(f"{name} not found in {LOCAL_BARRA_DIRS}")

    raise ValueError('BARRA_SOURCE must be "download_clip", "download_full" or "local"')


def build_barra_month(yyyymm, reader=read_barra):
    """
    Build one month of BARRA forcing in wflow names/units (precip in mm/h).

    Times are floored to the hour (BARRA hourly means are stamped hh:30)
    and put on an exact hourly axis.

    Parameters
    ----------
    yyyymm : str
    reader : function (var, yyyymm) -> DataArray. Swappable for testing.
    """
    keep = ("long_name", "standard_name", "units", "cell_methods")
    data = {}
    for barra_name, (wflow_name, factor) in VARIABLES.items():
        da = reader(barra_name, yyyymm)
        da = da.assign_coords(time=da["time"].dt.floor("h")).reindex(time=hourly_axis(yyyymm))
        attrs = {k: v for k, v in da.attrs.items() if k in keep}
        da = (da * factor).astype("float64")
        da.attrs = {"units": "mm h-1"} if wflow_name == "precip" else attrs
        data[wflow_name] = da.drop_vars([c for c in da.coords if c not in ("time", "lat", "lon")])
    return xr.Dataset(data)[FORCING_ORDER]


def step1_barra():
    """Make (or reuse) one clipped BARRA file per month. Returns the paths."""
    paths = []
    for yyyymm in months():
        path = out_path("1_barra_clipped", f"barra_{yyyymm}.nc")
        if need(path):
            print(f"STEP 1  {yyyymm}: reading BARRA ...", flush=True)
            save_netcdf(build_barra_month(yyyymm), path)
        paths.append(path)
    print("STEP 1  done")
    return paths


def load_barra(paths):
    """Open all monthly BARRA files as one Dataset (loaded in memory)."""
    return xr.concat([xr.open_dataset(p).load() for p in paths], dim="time")


# =============================================================================
# STEP 2 - gauges
# =============================================================================

def read_observations(times):
    """
    Read the gauge CSV and put it on the BARRA hours (UTC).

    - NZ local time -> UTC (DST-ambiguous hours dropped, as before)
    - shifted by OBS_SHIFT_HOURS
    - reindexed to the BARRA hourly times (missing hours = NaN)
    - gauges with no data, and EXCLUDE_GAUGES, are removed

    Parameters
    ----------
    times : pandas.DatetimeIndex  BARRA hourly times (UTC).

    Returns
    -------
    pandas.DataFrame  index = time (UTC), one column per gauge, mm per hour.
    """
    df = pd.read_csv(RAIN_CSV)
    local = pd.to_datetime(df.pop(TIME_COLUMN), dayfirst=True, errors="coerce")
    utc = (local.dt.tz_localize(OBS_TIMEZONE, ambiguous="NaT", nonexistent="shift_forward")
                .dt.tz_convert("UTC").dt.tz_localize(None))
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = utc + pd.Timedelta(hours=OBS_SHIFT_HOURS)
    df = df[df.index.notna()]
    df = df[~df.index.duplicated()]
    df = df.reindex(times)

    no_data = df.columns[df.isna().all()].tolist()
    df = df.drop(columns=no_data + [g for g in EXCLUDE_GAUGES if g in df.columns])
    print(f"STEP 2  {len(no_data)} gauges have no data in the period, "
          f"{len(EXCLUDE_GAUGES)} excluded by hand")
    return df


def select_gauges(obs, lat_grid, lon_grid):
    """
    Keep gauges that are in the CSV, in the shapefile and inside the box,
    then only ONE gauge per BARRA pixel (closest to the pixel centre).

    Returns
    -------
    geopandas.GeoDataFrame  with columns name, lon, lat, row, col, dist_deg.
    """
    import geopandas as gpd

    g = gpd.read_file(GAUGE_FILE).to_crs("EPSG:4326")
    g = g[g[GAUGE_NAME_COLUMN].isin(obs.columns)].copy()
    g["name"] = g[GAUGE_NAME_COLUMN]
    g["lon"], g["lat"] = g.geometry.x, g.geometry.y
    g = g[g.lon.between(LON_MIN, LON_MAX) & g.lat.between(LAT_MIN, LAT_MAX)]

    g["row"] = [int(np.abs(lat_grid - y).argmin()) for y in g.lat]
    g["col"] = [int(np.abs(lon_grid - x).argmin()) for x in g.lon]
    g["dist_deg"] = np.hypot(g.lon - lon_grid[g.col], g.lat - lat_grid[g.row])
    g = g.sort_values("dist_deg").drop_duplicates(["row", "col"]).sort_values("name")
    return g[["name", "lon", "lat", "row", "col", "dist_deg", "geometry"]]


def step2_gauges(barra):
    """Select gauges and save them plus the matched observations."""
    gauge_path = out_path("2_gauges", "gauges_one_per_pixel.geojson")
    obs_path = out_path("2_gauges", "observed_rain_utc.csv")
    if need(gauge_path) or need(obs_path):
        times = pd.DatetimeIndex(barra.time.values)
        obs = read_observations(times)
        gauges = select_gauges(obs, barra.lat.values, barra.lon.values)
        obs = obs[gauges.name.tolist()]
        gauges.to_file(gauge_path, driver="GeoJSON")
        obs.to_csv(obs_path, index_label="time")
    import geopandas as gpd
    gauges = gpd.read_file(gauge_path)
    obs = pd.read_csv(obs_path, index_col="time", parse_dates=["time"])
    print(f"STEP 2  done: {len(gauges)} gauges (one per pixel)")
    return gauges, obs


# =============================================================================
# STEP 3 - EQM + kriging
# =============================================================================

def eqm_bias_at_gauge(obs_series, sim_values, times):
    """
    Train EQM for one gauge and return the bias time series.

    Parameters
    ----------
    obs_series : pandas.Series   gauge rain on the BARRA hours (mm/h, NaN = missing)
    sim_values : numpy array     BARRA rain at the gauge pixel (mm/h)
    times      : DatetimeIndex   the BARRA hours

    Returns
    -------
    numpy array  bias = EQM-corrected BARRA - BARRA (mm/h), one value per hour.
    """
    import xsdba

    obs_da = xr.DataArray(obs_series.values, dims="time", coords={"time": times},
                          name="obs_rain", attrs={"units": "mm"})
    sim_da = xr.DataArray(sim_values, dims="time", coords={"time": times},
                          name="sim_rain", attrs={"units": "mm"})
    eqm = xsdba.EmpiricalQuantileMapping.train(obs_da, sim_da, kind=EQM_KIND,
                                               nquantiles=EQM_NQUANTILES, group="time")
    return (eqm.adjust(sim_da) - sim_da).values


def krige_bias(bias, gauge_lon, gauge_lat, lon_grid, lat_grid):
    """
    Spread gauge biases over the grid for one hour (Ordinary Kriging).

    - gauges with NaN bias are left out
    - no gauges            -> zero bias (BARRA kept)
    - < 3 gauges or all the same -> their mean bias everywhere
    - kriging fails        -> mean bias everywhere

    Returns
    -------
    numpy array (lat, lon)  bias field in mm/h.
    """
    from pykrige.ok import OrdinaryKriging

    ok = np.isfinite(bias)
    if ok.sum() == 0:
        return np.zeros((lat_grid.size, lon_grid.size))
    b = bias[ok]
    if ok.sum() < 3 or np.std(b) < 1e-6:
        return np.full((lat_grid.size, lon_grid.size), b.mean())
    try:
        model = OrdinaryKriging(gauge_lon[ok], gauge_lat[ok], b,
                                variogram_model="gaussian", enable_statistics=False)
        field, _ = model.execute("grid", lon_grid, lat_grid)
        return np.asarray(field)
    except Exception:
        return np.full((lat_grid.size, lon_grid.size), b.mean())


def step3_eqm(barra, gauges, obs):
    """
    EQM at every gauge, krige the biases each hour, add to BARRA, clip at 0.
    Saves 3_eqm/precip_eqm.nc and 3_eqm/gauge_bias.csv.
    """
    path = out_path("3_eqm", "precip_eqm.nc")
    if not need(path):
        print("STEP 3  exists, skipping")
        return xr.open_dataset(path)["precip"].load()

    precip = barra["precip"]
    times = pd.DatetimeIndex(precip.time.values)
    raw = precip.values

    print(f"STEP 3  EQM at {len(gauges)} gauges ...", flush=True)
    bias = np.column_stack([
        eqm_bias_at_gauge(obs[g.name], raw[:, g.row, g.col], times)
        for g in gauges.itertuples()
    ])
    pd.DataFrame(bias, index=times, columns=gauges.name).to_csv(
        out_path("3_eqm", "gauge_bias.csv"), index_label="time")

    print(f"STEP 3  kriging {len(times)} hours ...", flush=True)
    lon_grid, lat_grid = precip.lon.values, precip.lat.values
    glon, glat = gauges.lon.values, gauges.lat.values
    corrected = raw.copy()
    for t in range(len(times)):
        if np.all(np.nan_to_num(bias[t]) == 0):
            continue                                   # dry / no change: skip kriging
        corrected[t] = raw[t] + krige_bias(bias[t], glon, glat, lon_grid, lat_grid)
        if t % 2000 == 0:
            print(f"        {t}/{len(times)}", flush=True)
    corrected = np.where(np.isnan(raw), np.nan, np.maximum(corrected, 0.0))

    out = precip.copy(data=corrected)
    save_netcdf(out.to_dataset(name="precip"), path)
    print("STEP 3  done")
    return out


# =============================================================================
# STEP 4 - HIRDS upper tail
# =============================================================================

def hirds_on_grid(lat_grid, lon_grid):
    """
    Sample HIRDS 1-h depth (ARI = HIRDS_ARI) at the BARRA pixel centres.

    BARRA lon/lat are converted to HIRDS_CRS and the nearest HIRDS cell is
    taken. Points outside the HIRDS grid get NaN.

    Returns
    -------
    xarray.DataArray (lat, lon)  HIRDS depth in mm.
    """
    from pyproj import Transformer

    ds = xr.open_dataset(HIRDS_FILE)
    da = ds[HIRDS_VARIABLE]
    if "duration" in da.dims:
        da = da.isel(duration=0)
    da = da.sel(ARI=HIRDS_ARI, method="nearest").sortby("northing").sortby("easting").load()

    lon2d, lat2d = np.meshgrid(lon_grid, lat_grid)
    x, y = Transformer.from_crs("EPSG:4326", HIRDS_CRS, always_xy=True).transform(lon2d, lat2d)
    values = da.sel(easting=xr.DataArray(x, dims=("lat", "lon")),
                    northing=xr.DataArray(y, dims=("lat", "lon")), method="nearest").values

    dx = float(np.abs(np.diff(da.easting.values)).max())
    dy = float(np.abs(np.diff(da.northing.values)).max())
    outside = ((x < da.easting.min().item() - dx) | (x > da.easting.max().item() + dx) |
               (y < da.northing.min().item() - dy) | (y > da.northing.max().item() + dy))
    values = np.where(outside, np.nan, values)
    return xr.DataArray(values, dims=("lat", "lon"),
                        coords={"lat": lat_grid, "lon": lon_grid}, name="hirds")


def step4_hirds(precip_eqm):
    """
    Scale the upper tail of the EQM rain to match HIRDS.
    Saves 4_hirds/precip_eqm_hirds.nc and 4_hirds/hirds_ratio.nc.
    """
    path = out_path("4_hirds", "precip_eqm_hirds.nc")
    if not need(path):
        print("STEP 4  exists, skipping")
        return xr.open_dataset(path)["precip"].load()

    median_max = precip_eqm.groupby("time.year").max("time").median("year")
    hirds = hirds_on_grid(precip_eqm.lat.values, precip_eqm.lon.values)
    ratio = hirds / median_max
    ratio = ratio.where(np.isfinite(ratio) & (median_max > 0), 1.0)

    corrected = precip_eqm.where(precip_eqm < median_max, precip_eqm * ratio)
    corrected = corrected.where(precip_eqm.notnull())

    xr.Dataset({"hirds": hirds, "median_annual_max": median_max, "ratio": ratio}).to_netcdf(
        out_path("4_hirds", "hirds_ratio.nc"))
    save_netcdf(corrected.to_dataset(name="precip"), path)
    print(f"STEP 4  done (ratio min {float(ratio.min()):.2f}, "
          f"median {float(ratio.median()):.2f}, max {float(ratio.max()):.2f})")
    return corrected


# =============================================================================
# STEP 5 - write forcing
# =============================================================================

def step5_forcing(barra_paths, precip_final):
    """
    Write era5_hourly_YYYYMM.nc: BARRA variables with the corrected precip.
    """
    for yyyymm, path in zip(months(), barra_paths):
        out = out_path("5_forcing", f"era5_hourly_{yyyymm}.nc")
        if not need(out):
            continue
        ds = xr.open_dataset(path).load()
        ds["precip"] = precip_final.sel(time=ds.time)
        ds = ds.assign_coords(yyyymm=("time", np.full(ds.sizes["time"], yyyymm)))
        ds.attrs = {"title": "BARRA-R2 hourly forcing, rain corrected with gauges (EQM) and HIRDS",
                    "source": "BOM BARRA-R2 v1 (ERA5-driven); gauges; NIWA HIRDS",
                    "history": f"{pd.Timestamp.now():%Y-%m-%d %H:%M} barra_bias_correction_pipeline.py"}
        save_netcdf(ds, out)
    print(f"STEP 5  done: {os.path.join(WORK_DIR, '5_forcing')}")


def check_totals(barra, precip_eqm, precip_final, gauges, obs):
    """
    Save total rain at each gauge for the hours it has data:
    observed vs raw BARRA vs EQM vs EQM+HIRDS (mm).
    """
    rows = []
    for g in gauges.itertuples():
        has = obs[g.name].notna().values
        def total(da):
            return round(float(np.nansum(da.values[:, g.row, g.col][has])), 1)
        rows.append({"gauge": g.name, "hours_with_data": int(has.sum()),
                     "observed_mm": round(float(obs[g.name].sum()), 1),
                     "barra_raw_mm": total(barra["precip"]),
                     "eqm_mm": total(precip_eqm),
                     "eqm_hirds_mm": total(precip_final)})
    table = pd.DataFrame(rows)
    table.to_csv(out_path("check_totals_at_gauges.csv"), index=False)
    print("\nTotals at gauges (hours with data):")
    print(table.to_string(index=False))


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run STEP 1 to STEP 5 in order."""
    os.makedirs(WORK_DIR, exist_ok=True)
    barra_paths = step1_barra()
    barra = load_barra(barra_paths)
    gauges, obs = step2_gauges(barra)
    precip_eqm = step3_eqm(barra, gauges, obs)
    precip_final = step4_hirds(precip_eqm)
    step5_forcing(barra_paths, precip_final)
    check_totals(barra, precip_eqm, precip_final, gauges, obs)


if __name__ == "__main__":
    main()
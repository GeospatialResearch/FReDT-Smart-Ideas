"""
make_selwyn_barra_forcing.py
============================

Build hourly wflow forcing for the Selwyn (Waikirikiri) catchment from BARRA-R2,
in the same format as the Mataura ``era5_hourly_YYYYMM.nc`` files.

BARRA-R2 is the Bureau of Meteorology's regional reanalysis (0.11 deg, hourly,
driven by ERA5). The files are public on NCI's THREDDS server (no login).

Two modes (set ``MODE`` below)
------------------------------
"clip"  (recommended)
    Reads ONLY the bounding box from the server (OPeNDAP), converts the
    variables to wflow names/units and writes one forcing file per month:
        <OUT_DIR>/era5_hourly_YYYYMM.nc
    Small and fast: roughly a few MB per month.

"full"
    Downloads the ORIGINAL BARRA-R2 files for the whole AUS-11 domain
    (Australia + NZ + ocean), unchanged, one file per variable per month:
        <OUT_DIR>/raw/<var>/<original BARRA file name>.nc
    WARNING: very large (several GB per variable per month; roughly
    hundreds of GB for 6 variables x 25 months). Use this only if you
    want a local archive to clip other catchments from later.
    Once raw files exist, "clip" mode reads them from disk instead of
    the server, so you can run "full" once, then "clip" for any area.

Output variables (same as the Mataura example)
----------------------------------------------
    precip     mm h-1       <- pr * 3600        (kg m-2 s-1 -> mm per hour)
    pet        kg m-2 s-1   <- evspsblpot       (left unchanged, as in Mataura)
    temp       K            <- tas
    kin        W m-2        <- rsds  (incoming shortwave)
    kout       W m-2        <- rlus  (outgoing longwave)
    press_msl  Pa           <- psl
Times are UTC and floored to the hour (BARRA hourly means are stamped hh:30).

How to run
----------
    pip install xarray netCDF4 numpy pandas
    python make_selwyn_barra_forcing.py

Re-running is safe: months/files that already exist are skipped.
"""

import os
import time
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# SETTINGS - edit these
# =============================================================================

MODE = "clip"                      # "clip" or "full" (see top of file)

OUT_DIR = r"D:\Rainfall_example"       # where everything is saved
START, END = "2018-01", "2020-01"  # first and last month, both included

# Clip box in degrees (only used in "clip" mode).
# Default: Selwyn catchment plus a generous buffer
# (Main Divide to Banks Peninsula, Rakaia to Waimakariri).
LAT_MIN, LAT_MAX = -44.30, -42.60
LON_MIN, LON_MAX = 171.00, 173.20


# =============================================================================
# FIXED SETTINGS - normally no need to change
# =============================================================================

SERVER = "https://thredds.nci.org.au/thredds"
DATASET = "ob53/output/reanalysis/AUS-11/BOM/ERA5/historical/hres/BARRA-R2/v1/1hr"
VERSIONS = ["latest", "v20231001"]  # version folders on the server, tried in order

# BARRA variable name -> (wflow output name, multiply by)
VARIABLES = {
    "pr":         ("precip",    3600.0),
    "evspsblpot": ("pet",       1.0),
    "tas":        ("temp",      1.0),
    "rsds":       ("kin",       1.0),
    "rlus":       ("kout",      1.0),
    "psl":        ("press_msl", 1.0),
}

WGS84_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
    'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AXIS["Latitude",NORTH],AXIS["Longitude",EAST],AUTHORITY["EPSG","4326"]]'
)


# =============================================================================
# STEP 1 - where the files are
# =============================================================================

def barra_filename(var, yyyymm):
    """
    Return the official BARRA-R2 file name for one variable and one month.

    Parameters
    ----------
    var : str
        BARRA variable name, e.g. "pr".
    yyyymm : str
        Month, e.g. "201802".

    Returns
    -------
    str
        e.g. "pr_AUS-11_ERA5_historical_hres_BOM_BARRA-R2_v1_1hr_201802-201802.nc"
    """
    return f"{var}_AUS-11_ERA5_historical_hres_BOM_BARRA-R2_v1_1hr_{yyyymm}-{yyyymm}.nc"


def server_url(var, yyyymm, version, service):
    """
    Build the URL of one BARRA-R2 file on NCI THREDDS.

    Parameters
    ----------
    var, yyyymm : str
        Variable and month (see ``barra_filename``).
    version : str
        Version folder on the server, e.g. "latest".
    service : str
        "dodsC"      -> OPeNDAP, lets xarray read only a sub-area (clip mode).
        "fileServer" -> plain HTTP download of the whole file (full mode).

    Returns
    -------
    str
        The full URL.
    """
    return f"{SERVER}/{service}/{DATASET}/{var}/{version}/{barra_filename(var, yyyymm)}"


def local_raw_path(var, yyyymm):
    """
    Return where a full (unclipped) BARRA file is stored on disk in "full" mode.

    Returns
    -------
    str
        <OUT_DIR>/raw/<var>/<BARRA file name>
    """
    return os.path.join(OUT_DIR, "raw", var, barra_filename(var, yyyymm))


# =============================================================================
# STEP 2a - "full" mode: download original files
# =============================================================================

def download_full_file(var, yyyymm, retries=3):
    """
    Download one complete BARRA-R2 file (whole domain) to ``OUT_DIR/raw``.

    The file is written to "<name>.part" first and renamed when finished,
    so an interrupted download never looks like a complete file.
    Skips the file if it already exists.

    Parameters
    ----------
    var, yyyymm : str
        Variable and month.
    retries : int
        How many times to retry each version folder after a network error.
    """
    path = local_raw_path(var, yyyymm)
    if os.path.exists(path):
        print(f"   {var}: already downloaded")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)

    last_error = None
    for version in VERSIONS:
        url = server_url(var, yyyymm, version, "fileServer")
        for attempt in range(retries):
            try:
                print(f"   {var}: downloading {url}", flush=True)
                urllib.request.urlretrieve(url, path + ".part")
                os.replace(path + ".part", path)
                return
            except Exception as error:
                last_error = error
                if "404" in str(error):      # wrong version folder, try the next
                    break
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not download {var} {yyyymm}: {last_error}")


# =============================================================================
# STEP 2b - "clip" mode: read only the box
# =============================================================================

def read_clipped(var, yyyymm, retries=4):
    """
    Read one variable for one month, clipped to the LAT/LON box.

    Uses the local raw file if "full" mode already downloaded it,
    otherwise reads only the box from the server via OPeNDAP.

    Parameters
    ----------
    var, yyyymm : str
        Variable and month.
    retries : int
        Retries per version folder after a network error.

    Returns
    -------
    xarray.DataArray
        The variable on (time, lat, lon) inside the box, loaded into memory.
    """
    def clip(ds):
        return ds[var].sel(lat=slice(LAT_MIN, LAT_MAX),
                           lon=slice(LON_MIN, LON_MAX)).load()

    local = local_raw_path(var, yyyymm)
    if os.path.exists(local):
        with xr.open_dataset(local) as ds:
            return clip(ds)

    last_error = None
    for version in VERSIONS:
        url = server_url(var, yyyymm, version, "dodsC")
        for attempt in range(retries):
            try:
                with xr.open_dataset(url, engine="netcdf4") as ds:
                    return clip(ds)
            except Exception as error:
                last_error = error
                if "404" in str(error) or "not found" in str(error).lower():
                    break
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not read {var} {yyyymm}: {last_error}")


def to_hourly_axis(da, yyyymm):
    """
    Put a variable on an exact hourly time axis 00:00, 01:00, ... for the month.

    BARRA stamps hourly means at hh:30 and instantaneous values at hh:00.
    Flooring to the hour lines them up, matching the Mataura files.

    Parameters
    ----------
    da : xarray.DataArray
        Variable with a "time" dimension.
    yyyymm : str
        Month, used to build the target time axis.

    Returns
    -------
    xarray.DataArray
        Same data on the exact hourly axis (missing hours become NaN).
    """
    start = pd.Timestamp(f"{yyyymm[:4]}-{yyyymm[4:]}-01")
    hours = pd.date_range(start, start + pd.offsets.MonthBegin(1),
                          freq="h", inclusive="left")
    da = da.assign_coords(time=da["time"].dt.floor("h"))
    return da.reindex(time=hours)


def build_month(yyyymm, reader=read_clipped):
    """
    Build the wflow forcing dataset for one month.

    For each BARRA variable: read (clipped), align time, convert units,
    rename to the wflow name and keep the useful metadata.

    Parameters
    ----------
    yyyymm : str
        Month, e.g. "201802".
    reader : function
        Function (var, yyyymm) -> DataArray. Defaults to ``read_clipped``;
        can be swapped for testing.

    Returns
    -------
    xarray.Dataset
        Variables pet, precip, temp, kin, kout, press_msl on (time, lat, lon).
    """
    keep_attrs = ("long_name", "standard_name", "units", "cell_methods")
    data = {}

    for barra_name, (wflow_name, factor) in VARIABLES.items():
        da = to_hourly_axis(reader(barra_name, yyyymm), yyyymm)
        attrs = {k: v for k, v in da.attrs.items() if k in keep_attrs}
        da = (da * factor).astype("float64")
        # precip has no attributes in the Mataura files (units changed to mm/h)
        da.attrs = {} if wflow_name == "precip" else {**attrs, "grid_mapping": "crs"}
        extra_coords = [c for c in da.coords if c not in ("time", "lat", "lon")]
        data[wflow_name] = da.drop_vars(extra_coords)

    ds = xr.Dataset(data)[["pet", "precip", "temp", "kin", "kout", "press_msl"]]
    return add_metadata(ds, yyyymm)


def add_metadata(ds, yyyymm):
    """
    Add the coordinates and attributes used in the Mataura files
    (yyyymm, crs, spatial_ref, height, axis attributes, global attributes).

    Parameters
    ----------
    ds : xarray.Dataset
        Forcing dataset for one month.
    yyyymm : str
        Month label stored in the "yyyymm" coordinate.

    Returns
    -------
    xarray.Dataset
        The same dataset with metadata added.
    """
    ds = ds.assign_coords(
        yyyymm=("time", np.full(ds.sizes["time"], yyyymm)),
        crs=xr.DataArray(np.int32(0), attrs={"grid_mapping_name": "latitude_longitude",
                                             "earth_radius": 6371229.0}),
        spatial_ref=xr.DataArray(np.int32(0), attrs={"crs_wkt": WGS84_WKT,
                                                     "spatial_ref": WGS84_WKT,
                                                     "grid_mapping_name": "latitude_longitude"}),
        height=2.0,   # 2 m air temperature height
    )
    ds["time"].attrs = {"axis": "T", "standard_name": "time", "long_name": "time"}
    ds["lat"].attrs = {"standard_name": "latitude", "units": "degrees_north",
                       "axis": "Y", "long_name": "latitude"}
    ds["lon"].attrs = {"standard_name": "longitude", "units": "degrees_east",
                       "axis": "X", "long_name": "longitude"}
    ds.attrs = {
        "title": "BARRA-R2 hourly forcing (wflow variable names)",
        "source": "BOM BARRA-R2 v1 (ERA5-driven), NCI THREDDS ob53",
        "references": "https://doi.org/10.25914/1x6g-2v48",
        "clip_box": f"lat {LAT_MIN}..{LAT_MAX}, lon {LON_MIN}..{LON_MAX}",
        "history": f"{pd.Timestamp.now():%Y-%m-%d %H:%M} make_selwyn_barra_forcing.py",
    }
    return ds


def save_netcdf(ds, path):
    """
    Write a forcing dataset to NetCDF (compressed float32).

    Writes to "<path>.part" first, then renames, so a crash never leaves
    a half-written file with the final name.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to save.
    path : str
        Output file path.
    """
    encoding = {name: {"zlib": True, "complevel": 4, "dtype": "float32",
                       "_FillValue": np.float32(np.nan)}
                for name in ds.data_vars}
    encoding["time"] = {"units": "days since 1950-01-01",
                        "calendar": "proleptic_gregorian", "dtype": "float64"}
    ds.to_netcdf(path + ".part", encoding=encoding)
    os.replace(path + ".part", path)


def rain_summary(ds, yyyymm):
    """
    Quick check of how wet a month is, to spot possible flood events.

    Parameters
    ----------
    ds : xarray.Dataset
        Forcing dataset with "precip" in mm/h.
    yyyymm : str
        Month label.

    Returns
    -------
    dict
        month, wettest day, rain that day (box average, mm),
        highest hourly rain in any cell (mm), monthly total (box average, mm).
    """
    daily = ds["precip"].mean(["lat", "lon"]).resample(time="1D").sum()
    return {
        "month": yyyymm,
        "wettest_day": str(daily.idxmax().dt.date.values),
        "wettest_day_mm": round(float(daily.max()), 1),
        "max_hourly_cell_mm": round(float(ds["precip"].max()), 1),
        "monthly_total_mm": round(float(daily.sum()), 1),
    }


# =============================================================================
# MAIN
# =============================================================================

def run_full():
    """Download the original full-domain BARRA-R2 files for every month."""
    for month in pd.period_range(START, END, freq="M"):
        yyyymm = month.strftime("%Y%m")
        print(f"{yyyymm}:")
        for var in VARIABLES:
            download_full_file(var, yyyymm)
    print(f"\nDone. Raw files are in {os.path.join(OUT_DIR, 'raw')}")
    print('Set MODE = "clip" to make forcing files for any box from them.')


def run_clip():
    """
    Make one clipped forcing file per month and a rain summary table
    (<OUT_DIR>/rain_summary.csv), sorted wettest first.
    """
    summary = []
    for month in pd.period_range(START, END, freq="M"):
        yyyymm = month.strftime("%Y%m")
        path = os.path.join(OUT_DIR, f"era5_hourly_{yyyymm}.nc")

        if os.path.exists(path):
            print(f"{yyyymm}: exists, skipping")
            ds = xr.open_dataset(path)
        else:
            print(f"{yyyymm}: building ...", flush=True)
            ds = build_month(yyyymm)
            save_netcdf(ds, path)

        row = rain_summary(ds, yyyymm)
        ds.close()
        summary.append(row)
        print(f"   wettest day {row['wettest_day']}: {row['wettest_day_mm']} mm "
              f"(box average), max hourly {row['max_hourly_cell_mm']} mm")

    table = pd.DataFrame(summary).sort_values("wettest_day_mm", ascending=False)
    table.to_csv(os.path.join(OUT_DIR, "rain_summary.csv"), index=False)
    print("\nWettest months:")
    print(table.head(8).to_string(index=False))


def main():
    """Run the mode chosen in SETTINGS."""
    os.makedirs(OUT_DIR, exist_ok=True)
    if MODE == "full":
        run_full()
    elif MODE == "clip":
        run_clip()
    else:
        raise ValueError('MODE must be "clip" or "full"')


if __name__ == "__main__":
    main()
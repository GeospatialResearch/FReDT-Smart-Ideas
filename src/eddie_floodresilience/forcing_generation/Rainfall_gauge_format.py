"""
prepare_gauge_inputs.py
=======================

Turn rain-gauge data into the two STANDARD files used by
barra_bias_correction_pipeline.py:

    rain.csv     Time,Gauge A,Gauge B,...      (NZ local time, mm per hour)
                 01/01/2018 13:00,0.0,0.5,...
    gauges.csv   name,lon,lat                  (WGS84 degrees)
                 Gauge A,168.95,-46.10

Only this script changes between catchments; the pipeline stays the same.
Pick a recipe at the bottom (Mataura / Whirinaki), or copy one for a new
catchment (e.g. Selwyn) and point it at your files.

Building blocks
---------------
gauges_from_vector(path, name_column)          shapefile/GeoJSON, any CRS
gauges_from_xy_csv(path, name, x, y, crs)      CSV with coordinates, any CRS
                                               (e.g. NZTM Easting/Northing)
rain_from_table(path, time_column)             one CSV, time + one column per gauge
rain_from_file_per_gauge(folder, names, ...)   one CSV per gauge
write_standard(rain, gauges, out_folder)       checks names match and saves

Requirements:  pip install pandas geopandas
"""

import os

import pandas as pd


# =============================================================================
# Building blocks
# =============================================================================

def clean_name(name):
    """Remove non-breaking spaces and outer spaces from a gauge name."""
    return str(name).replace("\xa0", " ").strip()


def gauges_from_vector(path, name_column):
    """
    Gauge locations from a shapefile/GeoJSON (any CRS).

    Parameters
    ----------
    path : str          vector file with point geometries
    name_column : str   column holding the gauge names

    Returns
    -------
    pandas.DataFrame  columns name, lon, lat (WGS84).
    """
    import geopandas as gpd

    g = gpd.read_file(path).to_crs("EPSG:4326")
    return pd.DataFrame({"name": g[name_column].map(clean_name),
                         "lon": g.geometry.x, "lat": g.geometry.y})


def gauges_from_xy_csv(path, name_column, x_column, y_column, crs):
    """
    Gauge locations from a CSV with coordinates in any CRS.

    Example (NZTM):
        gauges_from_xy_csv("coordinates_nztm.csv", "Stations",
                           "Easting", "Northing", "EPSG:2193")

    Returns
    -------
    pandas.DataFrame  columns name, lon, lat (WGS84).
    """
    import geopandas as gpd

    df = pd.read_csv(path)
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[x_column], df[y_column]),
                         crs=crs).to_crs("EPSG:4326")
    return pd.DataFrame({"name": g[name_column].map(clean_name),
                         "lon": g.geometry.x, "lat": g.geometry.y})


def rain_from_table(path, time_column="Time", dayfirst=True):
    """
    Rain from ONE CSV with a time column and one column per gauge
    (e.g. Mataura rainfall_data_002.csv).

    Returns
    -------
    pandas.DataFrame  index = NZ local time, one column per gauge.
    """
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop(time_column), dayfirst=dayfirst, errors="coerce")
    df.columns = [clean_name(c) for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce")


def rain_from_file_per_gauge(folder, names, file_pattern, date_column="Date",
                             time_column="Time", rain_column="Rainfall",
                             time_format="%d/%m/%Y %I:%M:%S %p"):
    """
    Rain from ONE CSV PER GAUGE (e.g. Whirinaki '<station>_1995-2000 Hourly.csv').

    Parameters
    ----------
    folder : str          folder with the CSVs
    names : list of str   gauge names (used in the file names)
    file_pattern : str    file name with {name}, e.g. "{name}_1995-2000 Hourly.csv"
    date_column, time_column : str   combined as "<date> <time>" and parsed
                                     with time_format. Set date_column=None if
                                     time_column already holds date + time.
    rain_column : str     rainfall column (mm)

    Returns
    -------
    pandas.DataFrame  index = NZ local time, one column per gauge found.
    """
    series = {}
    for name in names:
        path = os.path.join(folder, file_pattern.format(name=name))
        if not os.path.exists(path):
            print(f"  no file for '{name}': {path}")
            continue
        df = pd.read_csv(path)
        text = df[time_column].astype(str)
        if date_column:
            text = df[date_column].astype(str) + " " + text
        index = pd.to_datetime(text, format=time_format, errors="coerce")
        s = pd.Series(pd.to_numeric(df[rain_column], errors="coerce").values, index=index)
        s = s[s.index.notna()]
        series[name] = s[~s.index.duplicated()]
    return pd.DataFrame(series).sort_index()


def write_standard(rain, gauges, out_folder):
    """
    Save rain.csv and gauges.csv in the standard format, keeping only
    gauges that have BOTH rain data and coordinates.

    Parameters
    ----------
    rain : DataFrame     index = NZ local time, one column per gauge (mm/h)
    gauges : DataFrame   columns name, lon, lat
    out_folder : str     where rain.csv and gauges.csv are written
    """
    os.makedirs(out_folder, exist_ok=True)
    gauges = gauges.drop_duplicates("name")
    both = [c for c in rain.columns if c in set(gauges.name)]
    only_rain = [c for c in rain.columns if c not in both]
    only_xy = [n for n in gauges.name if n not in both]
    if only_rain:
        print(f"  rain but no coordinates (left out): {only_rain}")
    if only_xy:
        print(f"  coordinates but no rain (left out): {only_xy}")

    rain = rain[both]
    rain.index = rain.index.strftime("%d/%m/%Y %H:%M")
    rain.to_csv(os.path.join(out_folder, "rain.csv"), index_label="Time")
    gauges = gauges.assign(lon=gauges.lon.round(6), lat=gauges.lat.round(6))
    gauges[gauges.name.isin(both)].to_csv(os.path.join(out_folder, "gauges.csv"), index=False)
    print(f"  wrote {len(both)} gauges to {os.path.join(out_folder, 'rain.csv')} and gauges.csv")


# =============================================================================
# Recipes - one per catchment
# =============================================================================

def prepare_mataura():
    """Mataura: one rain table + gauge shapefile (column 'Site')."""
    gauges = gauges_from_vector(
        r"H:\Julia\mataura_folder_002\Observed_data\Mataura"
        r"\mataura_rainfall_stations_with_full_values_002.shp", "Site")
    rain = rain_from_table(
        r"H:\Julia\mataura_folder_002\Observed_data\Mataura\rainfall data\rainfall_data_002.csv")
    write_standard(rain, gauges, r"D:\Digital_Twin_data\BARRA\Mataura\gauges")


def prepare_whirinaki():
    """Whirinaki: one CSV per station + station shapefile (column 'Stations')."""
    gauges = gauges_from_vector(
        r"H:\Julia\whirinaki_folder_002\rainfall_002"
        r"\whirinaki_rainfall_stations_with_full_values_002.shp", "Stations")
    rain = rain_from_file_per_gauge(
        r"H:\Julia\whirinaki_folder_002\rainfall_002\gauges",
        gauges.name.tolist(), "{name}_1995-2000 Hourly.csv")
    write_standard(rain, gauges, r"D:\Digital_Twin_data\BARRA\Whirinaki\gauges")


def prepare_selwyn():
    """
    Selwyn: fill in once you have the gauge data, using whichever
    building blocks match your files, then write_standard(...).
    """
    raise NotImplementedError("Point this recipe at your Selwyn gauge files first.")


if __name__ == "__main__":
    prepare_mataura()
    prepare_whirinaki()
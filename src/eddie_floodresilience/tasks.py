# -*- coding: utf-8 -*-
# Copyright © 2021-2026 Geospatial Research Institute Toi Hangarau
# LICENSE: https://github.com/GeospatialResearch/Digital-Twins/blob/master/LICENSE
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""
Runs backend tasks using Celery. Allowing for multiple long-running tasks to complete in the background.
Allows the frontend to send tasks and retrieve status later.
"""
import json
import logging
import pathlib
from typing import List, NamedTuple

import geopandas as gpd
from celery import chain, signals
from celery.signals import setup_logging as celery_setup_logging_signal
from celery.worker.consumer import Consumer
from kombu.exceptions import OperationalError
from pywps.app.exceptions import ProcessError
from shapely.geometry import box

from eddie.digitaltwin import data_to_db, setup_environment
from eddie.digitaltwin.caching.find_cached_result import find_cached_result
from eddie.digitaltwin.caching.store_cached_result import store_cached_result
# Registers the "StatsNZ", "LINZ" and "MFE" data providers, which the base data in static_boundary_instructions.json is
# fetched with. EDDIE core does not register them by itself, and importing this module is what does, so it must be
# imported wherever the data is fetched: here, in the Celery worker that runs the tasks.
import eddie.digitaltwin.nz_providers  # noqa: F401  # pylint: disable=unused-import
from eddie.digitaltwin.utils import setup_logging, LogLevel
from eddie.tasks import OnFailureStateTask, app  # pylint: disable=cyclic-import

from eddie_floodresilience import hydrological_and_hydrodynamic_pipeline
from eddie_floodresilience.hydrological_and_hydrodynamic_pipeline import MATAURA_AOI_BOUNDARY, WHIRINAKI_AOI_BOUNDARY
from eddie_floodresilience.hydrological.wflow_serve_data_generator import get_hydrograph_csv
from eddie_floodresilience.package_files import package_path, static_files_directory

log = logging.getLogger(__name__)

# The directory that EDDIE core serves static files from, which it takes relative to the directory a process runs from.
CORE_STATIC_FILES_DIRECTORY = pathlib.Path("./src/static/geo")


class DepthTimePlot(NamedTuple):
    """
    Represents the depths over time for a particular pixel location in a raster.
    Uses tuples and lists instead of Arrays or Dataframes because it needs to be easily serializable when communicating
    over message_broker.

    Attributes
    ----------
    depths : List[float]
        A list of all of the depths in m for the pixel. Parallels the times list
    times : List[float]
        A list of all of the times in s for the pixel. Parallels the depts list
    """

    depths: List[float]
    times: List[float]


def ensure_workers_active() -> None:
    """
    Check that a Celery worker is running, so a WPS process fails at once with a clear message and does not wait for
    a task that nothing will run.
    EDDIE core only checks this on its own endpoints and not on `/wps`, because not every plugin runs Celery tasks in
    its WPS processes. These processes always do, so they check it themselves.

    Raises
    ------
    ProcessError
        If no Celery worker answers, or the message broker cannot be reached. PyWPS shows its message to the client.
    """
    try:
        workers_active = bool(app.control.ping())
    except OperationalError:
        workers_active = False
    if not workers_active:
        logging.warning("Celery workers not active, may indicate a fault")
        raise ProcessError("Celery workers not active. The model cannot run until a worker is started.")


@celery_setup_logging_signal.connect
def configure_celery_logging(*_args: tuple, **_kwargs: dict) -> None:  # pylint: disable=missing-param-doc
    """Set up celery logging to use the same logging as if running the modules directly."""
    setup_logging(LogLevel.INFO)


def catchment_wkt_in_wgs84(aoi_boundary: list[float]) -> str:
    """
    Express an area modelled by this plugin as the WKT polygon that EDDIE core's `add_base_data_to_db` task takes.

    Parameters
    ----------
    aoi_boundary : list[float]
        The area as [xmin, ymin, xmax, ymax] in NZTM (EPSG:2193), as in the hydrological and hydrodynamic pipeline.

    Returns
    -------
    str
        The WKT of the area's polygon in WGS84 (EPSG:4326), which is the CRS that the task expects.
    """
    area = gpd.GeoDataFrame(geometry=[box(*aoi_boundary)], crs="EPSG:2193")
    return area.to_crs(4326).geometry.iloc[0].wkt


@app.task(base=OnFailureStateTask)
def add_static_files_to_geoserver() -> None:
    """
    Task to serve this plugin's static files (vector files, rasters and styles) in GeoServer.

    EDDIE core serves static files at the end of `add_base_data_to_db`, but only from `./src/static/geo` relative to
    the directory its process runs from. That is this plugin's directory only when the worker runs from the root of
    this repository, so the plugin serves its own directory here, wherever the worker runs from.
    If core's directory is the same one, core has already served the files, so they are not served again.
    The files are copied into the database and GeoServer, so this is slow, and is safe to repeat.
    """
    directory = static_files_directory()
    if directory.resolve() == CORE_STATIC_FILES_DIRECTORY.resolve():
        log.info(f"Static files in '{directory}' are already served by EDDIE core, so they are not served again.")
        return
    if not directory.is_dir():
        log.warning(f"Directory '{directory}' does not exist, so there are no static files to serve.")
        return
    log.info(f"Serving static files in '{directory}'.")
    engine = setup_environment.get_database()
    with engine.connect() as conn:
        data_to_db.serve_static_files(conn, directory)


@signals.worker_ready.connect
def on_startup(sender: Consumer, **_kwargs: None) -> None:  # pylint: disable=missing-param-doc
    """
    Start fetching the base data for the areas that this plugin models, and serving its static files, as soon as the
    Celery worker is ready.
    Without this the data is fetched when the first model runs, which makes that run slow, and GeoServer has no
    workspaces to show until then. EDDIE core's task skips what is already in the database, so repeating this on every
    worker start is cheap.
    The tasks are chained, so each starts when the one before it has finished. They create the same GeoServer
    workspaces and data stores, so running them at the same time can make them collide on a new GeoServer.

    Parameters
    ----------
    sender : Consumer
        The Celery worker node instance.
    """
    instructions_path = str(package_path(pathlib.Path("static_boundary_instructions.json")))
    # Immutable signatures, so that a task does not receive the result of the one before it as an extra argument
    base_data_tasks = [
        sender.app.signature(
            "eddie.tasks.add_base_data_to_db",
            args=[catchment_wkt_in_wgs84(aoi_boundary), instructions_path],
            immutable=True
        )
        for aoi_boundary in (MATAURA_AOI_BOUNDARY, WHIRINAKI_AOI_BOUNDARY)
    ]
    # Last, because it creates the same workspaces and data stores as the tasks before it
    static_files_task = sender.app.signature(add_static_files_to_geoserver.name, immutable=True)
    all_tasks = [*base_data_tasks, static_files_task]
    log.info(f"Worker ready: sending {len(all_tasks)} tasks, one after the other, to add the base and static data.")
    chain(*all_tasks).apply_async()


@app.task(base=OnFailureStateTask)
def cache_results(flood_model_id: int, process_id: str, process_parameters: dict) -> int:
    """
    Task to cache the parameters used to generate an existing model with the given model id, for faster retrieval.

    Parameters
    ----------
    flood_model_id : int
        The database id of the existing model output to attach the cached parameters to.
    process_id : str
        The identifier of the WPS process that produced the model, as namespaced by EDDIE core,
        e.g. "floodresilience.whirinaki1999".
    process_parameters : dict
        The input parameters to the model to cache, which must match for later retrieval.

    Returns
    -------
    int
        model_id re-returned to allow method chaining.
    """
    # No AOI is stored, so the cache only matches an identical process and parameters (a fixed-catchment study).
    store_cached_result(process_id, process_parameters, str(flood_model_id))
    return flood_model_id


@app.task(base=OnFailureStateTask)
def check_cache(process_id: str, process_parameters: dict) -> int | None:
    """
    Check the cache for a model output generated by the same process from identical process_parameters.

    Parameters
    ----------
    process_id : str
        The identifier of the WPS process requesting the model, as namespaced by EDDIE core,
        e.g. "floodresilience.whirinaki1999".
    process_parameters : dict
        The model input parameters, which must match exactly with the cached results for a positive match.

    Returns
    -------
    int | None
        Returns the matching model_id if a match is found. Otherwise, None.
    """
    # No AOI is passed, so only an identical process and parameters match (a fixed-catchment study).
    output_id = find_cached_result(process_id, process_parameters)
    # The cache stores output ids as text, but model ids are integers.
    return None if output_id is None else int(output_id)


@app.task(base=OnFailureStateTask)
def create_hydrological_and_hydrodynamic_model_whirinaki_1999(location_geojson: dict | None,
                                                              channel_geojson: dict | None) -> int:
    """
    Task to run a hydrological and hydronynamic model for Whirinaki.

    Parameters
    ----------
    location_geojson: dict | None
        A GeoJSON dict with polygons dictating where to change landcover.
    channel_geojson: dict | None
        A GeoJSON dict with linestrings dictating where to change elevation.

    Returns
    -------
    int
        The resultant flood model output ID.
    """
    landcover_scenario_gdf = read_location_geojson(location_geojson)
    engineer_scenario_gdf = read_line_geojson(channel_geojson)
    flood_model_output_id = hydrological_and_hydrodynamic_pipeline.run_simulation(
        'whirinaki',
        nature_scenario_gdf=landcover_scenario_gdf,
        engineer_scenario_gdf=engineer_scenario_gdf
    )
    return flood_model_output_id


@app.task(base=OnFailureStateTask)
def create_hydrological_and_hydrodynamic_model_mataura_2020(location_geojson: dict) -> int:
    """
    Task to run a hydrological and hydronynamic model for Mataura.

    Parameters
    ----------
    location_geojson: dict | None
        A GeoJSON dict with polygons dictating where to change landcover.

    Returns
    -------
    int
        The resultant flood model output ID.
    """
    landcover_scenario_gdf = read_location_geojson(location_geojson)
    flood_model_output_id = hydrological_and_hydrodynamic_pipeline.run_simulation(
        'mataura', nature_scenario_gdf=landcover_scenario_gdf
    )
    return flood_model_output_id


@app.task(base=OnFailureStateTask)
def read_hydrograph_data(flood_model_id: int, injection_point_feature_id: str) -> str:
    """
    Task to run read hydrograph data for an injection point.

    Parameters
    ----------
    flood_model_id: str
        The flood model output ID to find query hydrograph data for.
    injection_point_feature_id: str
        The FID of the specific injection point to query hydrograph data for.

    Returns
    -------
    str
        CSV formatted hydrograph data for an injection point.
    """
    return get_hydrograph_csv(flood_model_id, injection_point_feature_id)


def read_location_geojson(location_geojson: dict | None) -> gpd.GeoDataFrame | None:
    """
    Read a GeoJSON string and a landcover name into a GeoDataFrame,

    Parameters
    ----------
    location_geojson: str | None # todo this type seems wrong! (and also of course its wrong)
        A GeoJSON string with polygons dictating where to change landcover.

    Returns
    -------
    gpd.GeoDataFrame
        The GeoDataFrame containing polygons.

    Raises
    ------
    ValueError
        If the expected column 'landcover_name' is not present in the GeoJSON.
    """
    if location_geojson is None:
        return None
    geojson_str = json.dumps(location_geojson)
    landcover_scenario_gdf = gpd.read_file(geojson_str, driver="GeoJSON")

    # Check GDF contains the necessary landcover data
    if "landcover_name" not in landcover_scenario_gdf.columns:
        raise ValueError(f"Expected column 'landcover_name' in {landcover_scenario_gdf.columns}")

    return landcover_scenario_gdf


def read_line_geojson(location_geojson: dict | None) -> gpd.GeoDataFrame | None:
    """
    Read a GeoJSON string and a landcover name into a GeoDataFrame, #todo fix all comment and doc

    Parameters
    ----------
    location_geojson: str | None # todo this type seems wrong! (and also of course its wrong)
        A GeoJSON string with polygons dictating where to change landcover.

    Returns
    -------
    gpd.GeoDataFrame
        The GeoDataFrame containing polygons.

    Raises
    ------
    ValueError
        If the expected column 'landcover_name' is not present in the GeoJSON.
    """
    if location_geojson is None:
        return None
    geojson_str = json.dumps(location_geojson)
    engineering_scenario_gdf = gpd.read_file(geojson_str, driver="GeoJSON")

    # Check GDF contains the necessary landcover data
    if "type" not in engineering_scenario_gdf.columns:
        raise ValueError(f"Expected column 'type' in {engineering_scenario_gdf.columns}")

    return engineering_scenario_gdf

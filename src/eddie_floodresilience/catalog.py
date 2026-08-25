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
The TerriaJS catalogue groups that this plugin contributes to EDDIE core.

EDDIE core calls `catalog()` on every request to `/terria-catalog.json` and serves the groups above the GeoServer ones.
The home camera and basemaps are not here, they belong to the deployment's `terriajs/catalog.json`.
"""

from eddie_floodresilience.config import backend_public_url, geoserver_public_url
from eddie_floodresilience.hydrological_and_hydrodynamic_service import building_flood_status_catalog

# The name that EDDIE core namespaces this plugin's WPS process identifiers with, which is the name of this plugin's
# "eddie.plugins" entry point in pyproject.toml. A process identified "whirinaki1999" in processes.py is served as
# "floodresilience.whirinaki1999", which is the identifier that clients must use.
PLUGIN_NAME = "floodresilience"

_WPS_DESCRIPTION = "Model a land cover change scenario that will impact the flood scenario"
# The name and the plugin-local identifier of each WPS process, matching those in processes.py.
_WPS_PROCESSES = (
    ("Whirinaki 1999 Baseline", "whirinaki1999baseline"),
    ("Whirinaki 1999 Land Cover Change", "whirinaki1999"),
    ("Whirinaki 1999 Land Cover Change - Existing Layer", "whirinaki1999ExistingLayer"),
    ("Whirinaki 1999 Drainage", "whirinaki1999Drainage"),
    ("Mataura 2020 Baseline", "mataura2020baseline"),
    ("Mataura 2020 Land Cover Change", "mataura2020"),
    ("Mataura 2020 Land Cover Change - Existing Layer", "mataura2020ExistingLayer"),
)

_FLOOD_DEPTH_STYLE = "plasma_0_3m"
_DIFFERENCE_STYLE = "difference_r_b_0_2"
_LAND_COVER_STYLE = "landcover"


def _static_files_url(service: str) -> str:
    """
    Get the URL of an OGC service of the GeoServer "static_files" workspace.

    Parameters
    ----------
    service : str
        The OGC service, e.g. "wms" or "ows".

    Returns
    -------
    str
        The URL of the service.
    """
    return f"{geoserver_public_url()}/geoserver/static_files/{service}"


def _wps_scenarios_group() -> dict:
    """
    Create the group of WPS processes that model flood scenarios.

    Returns
    -------
    dict
        A TerriaJS catalogue group with an item for each of the plugin's WPS processes.
    """
    return {
        "type": "group",
        "name": "Model land cover change flood scenarios",
        "isOpen": True,
        "members": [
            {
                "type": "wps",
                "name": name,
                "description": _WPS_DESCRIPTION,
                "url": f"{backend_public_url()}/wps",
                "identifier": f"{PLUGIN_NAME}.{identifier}",
            }
            for name, identifier in _WPS_PROCESSES
        ],
    }


def _northland_flood_survey_group() -> dict:
    """
    Create the group of the March 2026 flood survey in Northland.

    Returns
    -------
    dict
        A TerriaJS catalogue group with the surveyed flood heights and the depth interpolated from them.
    """
    return {
        "type": "group",
        "name": "March 2026 Flood Survey - Northland Regional Council",
        "isOpen": True,
        "members": [
            {
                "type": "wfs",
                "name": "Flood Survey Points",
                "url": _static_files_url("ows"),
                "typeNames": "static_files:2026_flood_survey_heights",
                "maxFeatures": 300000,
                "styles": [
                    {
                        "id": "depth",
                        "color": {
                            "mapType": "continuous",
                            "maximumValue": 3,
                            "numberOfBins": 5,
                            "binMaximums": [0.6, 1.2, 1.8, 2.4, 3],
                            "colorPalette": "Plasma",
                        },
                        "point": {"null": {"marker": "square", "rotation": 45}},
                        "pointSize": {"nullSize": 25, "sizeFactor": 0, "sizeOffset": 30},
                    }
                ],
            },
            {
                "type": "wms",
                "name": "Interpolated Flood Depth",
                "url": _static_files_url("wms"),
                "layers": "2026_march_interpolated_depth",
                "styles": _FLOOD_DEPTH_STYLE,
                "opacity": 0.66,
                "isOpenInWorkbench": True,
            },
        ],
    }


def _scenario_group(
    name: str,
    scenario_id: int,
    land_cover_layer: str,
    flood_depth_layer: str,
    difference_layer: str | None = None,
    difference_label: str | None = None,
) -> dict:
    """
    Create the group of a land cover scenario, with its land cover, the depth of the 1999 flood, and its buildings.

    Parameters
    ----------
    name : str
        The name of the scenario, e.g. "Current Scenario".
    scenario_id : int
        The scenario id that the building flood status is served for. The negative ids are the pre-computed scenarios.
    land_cover_layer : str
        The name of the land cover layer of the scenario, in the GeoServer "static_files" workspace.
    flood_depth_layer : str
        The name of the maximum flood depth layer of the scenario, in the GeoServer "static_files" workspace.
    difference_layer : str | None = None
        The name of the layer of the difference in flood depth to the current scenario, if the scenario has one.
    difference_label : str | None = None
        How the difference layer is labelled, e.g. "Pasture Scenario". Required with `difference_layer`.

    Returns
    -------
    dict
        A TerriaJS catalogue group of the scenario.
    """
    members = [
        {
            "type": "wms",
            "name": f"{name} Land Cover",
            "url": _static_files_url("wms"),
            "layers": land_cover_layer,
            "styles": _LAND_COVER_STYLE,
            "opacity": 0.66,
            "isOpenInWorkbench": True,
        },
        {
            "type": "wms",
            "name": f"1999 Flood Event - {name}",
            "url": _static_files_url("wms"),
            "layers": flood_depth_layer,
            "styles": _FLOOD_DEPTH_STYLE,
            "isOpenInWorkbench": True,
        },
    ]
    if difference_layer is not None:
        members.append({
            "type": "wms",
            "name": f"1999 Flood Event - Difference - {difference_label}",
            "url": _static_files_url("wms"),
            "layers": difference_layer,
            "styles": _DIFFERENCE_STYLE,
            "isOpenInWorkbench": True,
        })
    members.append(building_flood_status_catalog(scenario_id, name))
    return {"type": "group", "name": name, "isOpen": True, "members": members}


def _maori_land_court_item() -> dict:
    """
    Create the item of the Māori Land Court block layer, a reference layer for the Northland demonstration.

    Returns
    -------
    dict
        A TerriaJS catalogue item with the Māori Land Court online blocks.
    """
    return {
        "type": "wms",
        "name": "Pātaka Whenua - Māori Land Court Online Blocks",
        "url": "https://api.service.maorilandcourt.govt.nz/geoserver/wms",
        "layers": "mlgis:mv_block_summary_view",
        "isOpenInWorkbench": True,
        "rectangle": {"west": 173.4, "north": -35.4, "east": 173.6, "south": -35.6},
    }


def catalog() -> list[dict]:
    """
    Create the TerriaJS catalogue entries that this plugin contributes to EDDIE core.
    This runs on every request for the catalogue, so it must stay fast and must not need the database or GeoServer.

    Returns
    -------
    list[dict]
        The WPS processes that model flood scenarios, followed by the Northland demonstration layers.
    """
    return [
        _wps_scenarios_group(),
        _maori_land_court_item(),
        _northland_flood_survey_group(),
        _scenario_group(
            "Current Scenario", -1, "valley_landuse_present_day", "flood_max_depth_origin_3857"
        ),
        _scenario_group(
            "Reforestation Scenario", -2, "valley_landuse_forest", "flood_max_depth_forest_3857",
            "forest_difference_clipped", "Reforestation Scenario"
        ),
        _scenario_group(
            "All Pasture Scenario", -3, "valley_landuse_pasture", "flood_max_depth_pasture_3857",
            "pasture_difference_clipped", "Pasture Scenario"
        ),
    ]


"catalog": [
    {
        "type": "wps",
        "name": "Whirinaki 1999 Drainage",
        "description": "Model a land cover change scenario that will impact the flood scenario",
        "url": "$BACKEND_URL/wps",
        "identifier": "whirinaki1999Drainage"
    },
    {
        "type": "group",
        "name": "Model land cover change flood scenarios",
        "isOpen": true,
        "members": [
            {
                "type": "wps",
                "name": "Whirinaki 1999 Baseline",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "whirinaki1999baseline"
            },
            {
                "type": "wps",
                "name": "Whirinaki 1999 Land Cover Change",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "whirinaki1999"
            },
            {
                "type": "wps",
                "name": "Whirinaki 1999 Land Cover Change - Existing Layer",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "whirinaki1999ExistingLayer"
            },
            {
                "type": "wps",
                "name": "Mataura 2020 Baseline",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "mataura2020baseline"
            },
            {
                "type": "wps",
                "name": "Mataura 2020 Land Cover Change",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "mataura2020"
            },
            {
                "type": "wps",
                "name": "Mataura 1999 Land Cover Change - Existing Layer",
                "description": "Model a land cover change scenario that will impact the flood scenario",
                "url": "$BACKEND_URL/wps",
                "identifier": "mataura2020ExistingLayer"
            }
        ]
    }
],

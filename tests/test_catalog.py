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

"""Tests for the TerriaJS catalogue that the plugin contributes to EDDIE core."""

import json
import pathlib
import tomllib
import unittest
from unittest import mock

import eddie_floodresilience
from eddie.geoserver import terria_catalogs
from eddie_floodresilience import catalog, processes

PYPROJECT_PATH = pathlib.Path(__file__).parent.parent / "pyproject.toml"


def _wps_items(groups: list[dict]) -> list[dict]:
    """
    Find every WPS item within the catalogue groups.

    Parameters
    ----------
    groups : list[dict]
        The catalogue groups.

    Returns
    -------
    list[dict]
        The catalogue items of type "wps".
    """
    return [item for group in groups for item in group.get("members", []) if item["type"] == "wps"]


class CatalogTest(unittest.TestCase):
    """Tests for catalog."""

    def test_is_serialisable_to_json(self):
        json.dumps(catalog.catalog())

    def test_wps_items_use_the_identifiers_that_core_gives_the_processes(self):
        # Core serves each process as "<entry point name>.<identifier>", so a catalogue item with any other
        # identifier points Terria at a process that does not exist.
        expected = {f"{catalog.PLUGIN_NAME}.{process.identifier}" for process in processes.processes}
        actual = {item["identifier"] for item in _wps_items(catalog.catalog())}
        self.assertEqual(expected, actual)

    def test_plugin_name_matches_the_entry_point_name(self):
        with open(PYPROJECT_PATH, "rb") as pyproject_file:
            entry_points = tomllib.load(pyproject_file)["project"]["entry-points"]["eddie.plugins"]
        self.assertEqual({catalog.PLUGIN_NAME: "eddie_floodresilience"}, entry_points)

    def test_wps_items_point_at_the_backend_wps_endpoint(self):
        for item in _wps_items(catalog.catalog()):
            self.assertTrue(item["url"].endswith("/wps"), item["name"])

    def test_includes_the_northland_demonstration_layers(self):
        names = {item["name"] for group in catalog.catalog() for item in [group] + group.get("members", [])}
        self.assertIn("March 2026 Flood Survey - Northland Regional Council", names)
        self.assertIn("Building Flood Status - Current Scenario", names)

    def test_building_layers_are_served_for_each_precomputed_scenario(self):
        view_parameters = sorted(
            item["parameters"]["viewparams"]
            for group in catalog.catalog()
            for item in group.get("members", [])
            if item["type"] == "wfs" and "parameters" in item
        )
        self.assertEqual(["scenario:-1", "scenario:-2", "scenario:-3"], view_parameters)

    def test_core_loads_the_catalogue_from_the_plugin(self):
        # Core finds the plugin's catalog() in its own catalog.py, and serves its groups before the GeoServer ones.
        with mock.patch.object(terria_catalogs.EnvVariable, "EDDIE_AUTOSERVE_CATALOG", False):
            served = terria_catalogs.get_terria_catalog([eddie_floodresilience])
        self.assertEqual(catalog.catalog(), served["catalog"])


if __name__ == "__main__":
    unittest.main()

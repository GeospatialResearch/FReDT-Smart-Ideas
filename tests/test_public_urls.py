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
Tests for the public URLs that links in the Terria catalogue and in WPS responses are built from.
Behind an ingress, browsers reach the twin on one origin, so those links must not use the hosts and ports of the
containers.
"""

import json
import unittest
from unittest import mock

from eddie_floodresilience import catalog
from eddie_floodresilience import config
from eddie_floodresilience import hydrological_and_hydrodynamic_service as hh_service
from eddie_floodresilience.config import EnvVariable

INGRESS_URL = "https://twin.example.org"
THIRD_PARTY_HOST = "maorilandcourt"


def _with_public_url(public_url: str) -> mock._patch:
    """
    Patch the twin's public URL, as EDDIE core reads it from EDDIE_PUBLIC_URL.

    Parameters
    ----------
    public_url : str
        The public URL, or an empty string when there is no ingress.

    Returns
    -------
    mock._patch
        The patch, to use as a context manager.
    """
    return mock.patch.object(EnvVariable, "EDDIE_PUBLIC_URL", public_url)


def _with_backend(host: str, port: str) -> mock._patch:
    """
    Patch where browsers reach the backend when there is no ingress.

    Parameters
    ----------
    host : str
        The backend host, including the scheme.
    port : str
        The backend port, or an empty string when there is none.

    Returns
    -------
    mock._patch
        The patch, to use as a context manager.
    """
    return mock.patch.multiple(EnvVariable, BACKEND_HOST=host, BACKEND_PORT=port)


def _catalog_items(groups: list[dict]) -> list[dict]:
    """
    Flatten catalogue groups into their items, leaving out the third party layers that this plugin does not host.

    Parameters
    ----------
    groups : list[dict]
        The catalogue groups.

    Returns
    -------
    list[dict]
        The items of the groups that have a URL on the twin.
    """
    items = [item for group in groups for item in group.get("members", [group])]
    return [item for item in items if "url" in item and THIRD_PARTY_HOST not in item["url"]]


class GeoserverPublicUrlTest(unittest.TestCase):
    """Tests for geoserver_public_url."""

    def test_without_ingress_uses_the_geoserver_host_and_port(self):
        with _with_public_url(""), \
                mock.patch.object(EnvVariable, "GEOSERVER_HOST", "http://localhost"), \
                mock.patch.object(EnvVariable, "GEOSERVER_PORT", "8088"):
            self.assertEqual("http://localhost:8088", config.geoserver_public_url())

    def test_behind_ingress_uses_the_public_url(self):
        with _with_public_url(INGRESS_URL), \
                mock.patch.object(EnvVariable, "GEOSERVER_HOST", "http://localhost"), \
                mock.patch.object(EnvVariable, "GEOSERVER_PORT", "8088"):
            self.assertEqual(INGRESS_URL, config.geoserver_public_url())


class BackendPublicUrlTest(unittest.TestCase):
    """Tests for backend_public_url."""

    def test_without_ingress_uses_the_backend_host_and_port(self):
        with _with_public_url(""), _with_backend("http://localhost", "5000"):
            self.assertEqual("http://localhost:5000", config.backend_public_url())

    def test_without_ingress_and_without_a_port_uses_the_host_alone(self):
        # In a cloud environment there is no port, because it comes from using https.
        with _with_public_url(""), _with_backend("https://api.example.org", ""):
            self.assertEqual("https://api.example.org", config.backend_public_url())

    def test_behind_ingress_is_served_under_api(self):
        with _with_public_url(INGRESS_URL), _with_backend("http://localhost", "5000"):
            self.assertEqual(f"{INGRESS_URL}/api", config.backend_public_url())

    def test_the_old_backend_url_setting_is_gone(self):
        # It was only read from the environment variable that the backend container sets, so workers got a different
        # value. Use backend_public_url instead.
        self.assertFalse(hasattr(EnvVariable, "BACKEND_URL"))


class CatalogUrlsTest(unittest.TestCase):
    """Tests that the plugin's catalogue links follow the public URL."""

    def test_behind_ingress_no_link_uses_a_container_host_or_port(self):
        with _with_public_url(INGRESS_URL), _with_backend("http://localhost", "5000"):
            urls = [item["url"] for item in _catalog_items(catalog.catalog())]

        self.assertTrue(urls)
        for url in urls:
            self.assertTrue(url.startswith(INGRESS_URL), url)
            self.assertNotIn("localhost", url)

    def test_behind_ingress_wps_is_under_api(self):
        with _with_public_url(INGRESS_URL), _with_backend("http://localhost", "5000"):
            wps_urls = {item["url"] for item in _catalog_items(catalog.catalog()) if item["type"] == "wps"}

        self.assertEqual({f"{INGRESS_URL}/api/wps"}, wps_urls)

    def test_behind_ingress_geoserver_layers_are_under_geoserver(self):
        with _with_public_url(INGRESS_URL), _with_backend("http://localhost", "5000"):
            layer_urls = {item["url"] for item in _catalog_items(catalog.catalog()) if item["type"] in ("wms", "wfs")}

        self.assertTrue(layer_urls)
        for url in layer_urls:
            self.assertTrue(url.startswith(f"{INGRESS_URL}/geoserver/"), url)

    def test_without_ingress_links_are_unchanged(self):
        with _with_public_url(""), _with_backend("http://localhost", "5000"), \
                mock.patch.object(EnvVariable, "GEOSERVER_HOST", "http://localhost"), \
                mock.patch.object(EnvVariable, "GEOSERVER_PORT", "8088"):
            items = _catalog_items(catalog.catalog())

        self.assertEqual({"http://localhost:5000/wps"}, {item["url"] for item in items if item["type"] == "wps"})
        survey_points = next(item for item in items if item["name"] == "Flood Survey Points")
        self.assertEqual("http://localhost:8088/geoserver/static_files/ows", survey_points["url"])


class ServiceUrlsTest(unittest.TestCase):
    """Tests that the catalogue items that the WPS processes return follow the public URL."""

    def test_behind_ingress_building_layer_is_served_under_geoserver(self):
        with _with_public_url(INGRESS_URL):
            item = hh_service.building_flood_status_catalog(1, "Baseline")

        self.assertTrue(item["url"].startswith(f"{INGRESS_URL}/geoserver/"), item["url"])

    def test_behind_ingress_hydrograph_csv_is_served_under_api(self):
        with _with_public_url(INGRESS_URL), _with_backend("http://localhost", "5000"):
            item = json.dumps(hh_service.hydrograph_injection_point_catalog(1, "Baseline"))

        self.assertIn(f"{INGRESS_URL}/api/hydrographs/scenarios/1/", item)
        self.assertIn(f"{INGRESS_URL}/geoserver/", item)
        self.assertNotIn("localhost", item)


if __name__ == "__main__":
    unittest.main()

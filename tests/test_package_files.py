# Copyright ? 2021-2026 Geospatial Research Institute Toi Hangarau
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
Tests for finding the data files that ship inside the package.
EDDIE core runs the plugin from its own working directory, so none of these may depend on the current directory.
"""

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import eddie_floodresilience
from eddie_floodresilience import hydrological_and_hydrodynamic_service as hh_service
from eddie_floodresilience.flood_model import serve_model
from eddie_floodresilience.package_files import package_path, static_files_directory

PACKAGED_FILES = [
    pathlib.Path("static_boundary_instructions.json"),
    pathlib.Path("flood_model/templates/viridis_raster.sld"),
    pathlib.Path("flood_model/templates/flood_depth_infobox.mustache"),
    pathlib.Path("flood_model/templates/plot_infobox_template.html"),
]


class RunsFromOtherDirectory(unittest.TestCase):
    """Base class for tests that run in a directory that is not this repository, like EDDIE core's celery worker."""

    def setUp(self):
        self.original_directory = os.getcwd()
        self.other_directory = tempfile.TemporaryDirectory()
        os.chdir(self.other_directory.name)
        self.addCleanup(self.other_directory.cleanup)
        self.addCleanup(os.chdir, self.original_directory)


class PackagedFilesTest(RunsFromOtherDirectory):
    """Tests that the files that ship with this plugin are found from another directory."""

    def test_every_packaged_file_is_found_from_another_directory(self):
        for relative_path in PACKAGED_FILES:
            with self.subTest(relative_path=str(relative_path)):
                path = package_path(relative_path)
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)

    def test_path_is_inside_the_installed_plugin_package(self):
        # The binding must point at this plugin and not at EDDIE core or a subpackage.
        package_directory = pathlib.Path(eddie_floodresilience.__file__).parent
        path = package_path(pathlib.Path("static_boundary_instructions.json"))
        self.assertEqual(package_directory, path.parent)

    def test_bad_paths_are_rejected_like_in_core(self):
        with self.assertRaises(ValueError):
            package_path(pathlib.Path("../config.py"))

    def test_instructions_are_readable(self):
        path = package_path(pathlib.Path("static_boundary_instructions.json"))
        self.assertIn("instruction_1", json.loads(path.read_text(encoding="utf-8")))


class StaticFilesDirectoryTest(RunsFromOtherDirectory):
    """Tests for the directory of static files that the plugin serves in GeoServer."""

    def test_directory_is_found_from_another_directory(self):
        directory = static_files_directory()
        self.assertTrue(directory.is_absolute())
        self.assertTrue(directory.is_dir())

    def test_directory_is_the_one_in_this_repository(self):
        repository_root = pathlib.Path(eddie_floodresilience.__file__).resolve().parents[2]
        self.assertEqual(repository_root / "src" / "static" / "geo", static_files_directory().resolve())

    def test_directory_holds_the_styles_of_this_plugin(self):
        # The four styles are committed, so they are there in a fresh checkout.
        self.assertIn("plasma_0_3m.sld", [path.name for path in static_files_directory().iterdir()])


class ViridisStyleTest(RunsFromOtherDirectory):
    """Tests for the GeoServer style that the plugin uploads for its model outputs."""

    def test_viridis_style_is_uploaded_from_the_package(self):
        with mock.patch.object(serve_model.geoserver, "add_style") as add_style:
            serve_model.create_viridis_style_if_not_exists()

        uploaded_path = add_style.call_args.args[0]
        self.assertEqual("viridis_raster.sld", uploaded_path.name)
        self.assertTrue(uploaded_path.is_file())
        self.assertEqual({"replace": True}, add_style.call_args.kwargs)


class InfoboxTemplatesTest(RunsFromOtherDirectory):
    """Tests for the Terria catalogue items that read a template from the package."""

    def test_flood_depth_catalog_reads_its_template_from_another_directory(self):
        catalog_item = hh_service.flood_depth_catalog(1, "Baseline")
        self.assertEqual("wms", catalog_item["type"])

    def test_hydrograph_catalog_reads_its_template_from_another_directory(self):
        catalog_item = hh_service.hydrograph_injection_point_catalog(1, "Baseline")
        self.assertEqual("wfs", catalog_item["type"])


if __name__ == "__main__":
    unittest.main()

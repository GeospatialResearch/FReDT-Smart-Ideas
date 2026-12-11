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
Tests for the instructions file that EDDIE core reads to fetch the base geospatial data.
EDDIE core checks each instruction when a model runs, so a file that breaks its rules only fails then, in the worker.
These tests check the rules offline. The URLs are not checked, because that needs the internet.
"""

import json
import pathlib
import unittest

import pandas as pd

from eddie.digitaltwin.instructions_records_to_db import FetchMode, get_non_existing_records, validate_instruction_fields
from eddie_floodresilience.package_files import package_path


class StaticBoundaryInstructionsTest(unittest.TestCase):
    """Tests for static_boundary_instructions.json."""

    @classmethod
    def setUpClass(cls):
        path = package_path(pathlib.Path("static_boundary_instructions.json"))
        cls.instructions = json.loads(path.read_text(encoding="utf-8"))

    def test_every_instruction_meets_the_rules_of_eddie_core(self):
        for section, instruction in self.instructions.items():
            with self.subTest(section=section):
                validate_instruction_fields(section, instruction)

    def test_layer_ids_are_text_like_the_database_column(self):
        # EDDIE core finds out which instructions are already stored by comparing their layer_id with the text column
        # in the database. A number never equals text, so every worker start would add the same records again.
        for section, instruction in self.instructions.items():
            with self.subTest(section=section):
                self.assertIsInstance(instruction["layer_id"], str)

    def test_instructions_already_stored_are_not_treated_as_new(self):
        # The check that EDDIE core makes on every run, with the records as the database returns them.
        stored = pd.DataFrame({
            "data_provider": [instruction["data_provider"] for instruction in self.instructions.values()],
            "layer_id": [str(instruction["layer_id"]) for instruction in self.instructions.values()],
        })
        instructions = pd.DataFrame(self.instructions).transpose().reset_index(names="section")

        self.assertTrue(get_non_existing_records(instructions, stored).empty)

    def test_the_regions_are_fetched_in_full(self):
        # They cover all of New Zealand, and are small enough to fetch once.
        regions = [instruction for instruction in self.instructions.values()
                   if instruction["table_name"].startswith("region_geometry")]
        self.assertEqual(2, len(regions))
        for instruction in regions:
            with self.subTest(table_name=instruction["table_name"]):
                self.assertEqual(FetchMode.FULL, instruction["fetch_mode"])
                self.assertNotIn("unique_column_name", instruction)

    def test_the_building_outlines_are_fetched_for_the_area_of_interest_only(self):
        # There are millions of buildings, so only those in the modelled area are fetched, keyed by their id.
        # Found by its table name and not its section name, which is only a label.
        building_outlines = next(
            instruction for instruction in self.instructions.values()
            if instruction["table_name"] == "nz_building_outlines"
        )
        self.assertEqual(FetchMode.AOI, building_outlines["fetch_mode"])
        self.assertEqual("building_outline_id", building_outlines["unique_column_name"])


if __name__ == "__main__":
    unittest.main()

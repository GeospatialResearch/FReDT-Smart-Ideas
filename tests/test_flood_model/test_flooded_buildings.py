# Copyright © 2023-2025 Geospatial Research Institute Toi Hangarau
# LICENSE: https://github.com/GeospatialResearch/Digital-Twins/blob/master/LICENSE

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import box
from sqlalchemy import BigInteger

from eddie_floodresilience.flood_model import flooded_buildings
from eddie_floodresilience.flood_model.flooded_buildings import categorise_buildings_as_flooded
from eddie_floodresilience.tables import BuildingFloodStatus


class CategoriseBuildingsAsFloodedTest(unittest.TestCase):

    def setUp(self) -> None:
        data_dir = "tests/test_flood_model/data"
        self.flood_polygons = GeoDataFrame.from_file(f"{data_dir}/flood_polygon_test.geojson")
        self.building_polygons = GeoDataFrame.from_file(f"{data_dir}/flood_building_test.geojson")

    def test_correct_flooded_buildings(self):
        """
        Tests a series of cases of non-flooded and flooded buildings.
        Check the labels in self.building_polygons to see the details of each case
        """
        flooded_gdf = categorise_buildings_as_flooded(self.building_polygons, self.flood_polygons)

        correct_flood_categories = np.array([False, True, True, True, True]) # To understand the values of this array, check the labels in the file supplied by self.building_polygons
        self.assertTrue((flooded_gdf["is_flooded"].values == correct_flood_categories).all())

    def test_flood_polygons_in_another_crs(self) -> None:
        """Flood polygons in a different CRS from the buildings are reprojected, so the result is the same."""
        expected = categorise_buildings_as_flooded(self.building_polygons, self.flood_polygons)
        # Buildings in the working CRS stored in the database, flood polygons in the CRS of the flood model
        buildings_in_utm = self.building_polygons.to_crs(32759)
        flooded_gdf = categorise_buildings_as_flooded(buildings_in_utm, self.flood_polygons)

        self.assertEqual(len(expected), len(flooded_gdf))
        self.assertTrue((flooded_gdf["is_flooded"].values == expected["is_flooded"].values).all())
        self.assertTrue(flooded_gdf["is_flooded"].any())


class StoreFloodedBuildingsInDatabaseTest(unittest.TestCase):
    """Tests for the table that flooded buildings are stored in."""

    def test_building_outline_id_is_bigint(self) -> None:
        """The id must match the type of nz_building_outlines.building_outline_id, or the GeoServer view join fails."""
        column_type = BuildingFloodStatus.__table__.c.building_outline_id.type
        self.assertIsInstance(column_type, BigInteger)

    def test_table_is_created_before_appending(self) -> None:
        """The table is created from the model before pandas appends to it, rather than pandas inferring the types."""
        calls = mock.Mock()
        buildings = pd.DataFrame({"is_flooded": [True, False]}, index=pd.Index([1, 2], name="building_outline_id"))
        conn = mock.Mock()
        with mock.patch.object(flooded_buildings, "create_table", calls.create_table), \
                mock.patch.object(pd.DataFrame, "to_sql", calls.to_sql), \
                mock.patch.object(flooded_buildings, "create_building_database_views_if_not_exists", calls.views):
            flooded_buildings.store_flooded_buildings_in_database(conn, buildings, 7)

        self.assertEqual(["create_table", "to_sql", "views"], [call[0] for call in calls.mock_calls])
        calls.create_table.assert_called_once_with(conn, BuildingFloodStatus)
        self.assertTrue((buildings["flood_model_id"] == 7).all())


class RetrieveBuildingOutlinesTest(unittest.TestCase):
    """Tests for the query that selects buildings in an area."""

    def test_area_is_transformed_into_the_table_srid(self) -> None:
        """The area is in the CRS it came with, the table in the working CRS, so the query must transform between."""
        area = GeoDataFrame(geometry=[box(1641148, 6072532, 1642796, 6076268)], crs="EPSG:2193")
        with mock.patch.object(flooded_buildings.gpd.GeoDataFrame, "from_postgis") as from_postgis:
            flooded_buildings.retrieve_building_outlines(mock.Mock(), area)

        query = str(from_postgis.call_args.args[0])
        self.assertIn("ST_Transform", query)
        self.assertIn("Find_SRID", query)
        self.assertEqual("2193", str(from_postgis.call_args.args[0].compile().params["crs"]))


if __name__ == "__main__":
    unittest.main()

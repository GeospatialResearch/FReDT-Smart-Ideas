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

"""Tests for fetching REC data from NIWA, using a local HTTP server instead of the real ArcGIS service."""

import gzip
import json
import unittest
import zlib
from typing import Dict, List, Optional

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from src.eddie_floodresilience.dynamic_boundary_conditions.river import river_data_from_niwa

FEATURE_RESPONSE = {
    "spatialReference": {"wkid": 4326},
    "features": [
        {"attributes": {"OBJECTID": 1, "NZReach": 10}, "geometry": {"paths": [[[172.0, -43.0], [172.1, -43.1]]]}},
        {"attributes": {"OBJECTID": 2, "NZReach": 11}, "geometry": {"paths": [[[172.1, -43.1], [172.2, -43.2]]]}},
    ],
}


class TestFetchRecData(unittest.IsolatedAsyncioTestCase):
    """Tests for `fetch_rec_data`."""

    async def asyncSetUp(self) -> None:
        """Start a local server whose response encoding and body can be changed per test."""
        self.encoding: Optional[str] = None
        self.body: Dict = FEATURE_RESPONSE
        self.requests: List[web.Request] = []
        app = web.Application()
        app.router.add_get("/query", self.handler)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)

    async def handler(self, request: web.Request) -> web.Response:
        """Respond with the configured body, compressed with the configured encoding."""
        self.requests.append(request)
        raw = json.dumps(self.body).encode("utf-8")
        headers = {}
        if self.encoding == "gzip":
            raw, headers["Content-Encoding"] = gzip.compress(raw), "gzip"
        elif self.encoding == "deflate":
            raw, headers["Content-Encoding"] = zlib.compress(raw), "deflate"
        return web.Response(body=raw, headers=headers, content_type="application/json")

    async def fetch(self):
        """Call `fetch_rec_data` against the local server."""
        async with aiohttp.ClientSession() as session:
            return await river_data_from_niwa.fetch_rec_data(session, {"f": "json"}, str(self.server.make_url("/query")))

    async def test_gzip_response_is_decoded(self) -> None:
        """A gzip-compressed response is parsed into a GeoDataFrame."""
        self.encoding = "gzip"
        result = await self.fetch()
        self.assertEqual(2, len(result))
        self.assertEqual([1, 2], list(result["OBJECTID"]))
        self.assertEqual(4326, result.crs.to_epsg())

    async def test_deflate_response_is_decoded(self) -> None:
        """A deflate-compressed response is parsed into a GeoDataFrame."""
        self.encoding = "deflate"
        self.assertEqual(2, len(await self.fetch()))

    async def test_uncompressed_response_is_decoded(self) -> None:
        """An uncompressed response (which the old brotli-only code could not handle) is parsed."""
        self.encoding = None
        self.assertEqual(2, len(await self.fetch()))

    async def test_brotli_is_not_requested(self) -> None:
        """The request must not advertise brotli, so the server never sends data needing the brotli decoder."""
        await self.fetch()
        accepted = [e.strip() for e in self.requests[0].headers["Accept-Encoding"].split(",")]
        self.assertNotIn("br", accepted)
        self.assertIn("gzip", accepted)

    async def test_error_response_gives_empty_dataframe(self) -> None:
        """An ArcGIS error payload yields an empty GeoDataFrame rather than raising."""
        self.encoding = "gzip"
        self.body = {"error": {"code": 400, "message": "Invalid query"}}
        self.assertTrue((await self.fetch()).empty)


if __name__ == "__main__":
    unittest.main()

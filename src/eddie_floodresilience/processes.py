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
The WPS processes that this plugin contributes to EDDIE core.

EDDIE core collects the `processes` list from every plugin into its single PyWPS Service, mounted at `/wps`.
Core renames each process to "<plugin name>.<identifier>", e.g. "floodresilience.whirinaki1999",
using the plugin name declared in this package's `eddie.plugins` entry point.
That namespaced identifier is also the process_id used by the cache, so do not namespace identifiers here.
"""

from eddie_floodresilience import hydrological_and_hydrodynamic_service as hh_service

processes = [
    hh_service.Whirinaki1999BaselineProcessService(),
    hh_service.Whirinaki1999ScenarioProcessService(),
    hh_service.Whirinaki1999LayerScenarioProcessService(),
    hh_service.Whirinaki1999DrainageScenarioProcessService(),
    hh_service.Mataura2020BaselineProcessService(),
    hh_service.Mataura2020ScenarioProcessService(),
    hh_service.Mataura2020LayerScenarioProcessService()
]

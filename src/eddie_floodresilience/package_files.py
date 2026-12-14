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
Find the data files that ship inside this plugin, such as templates and instructions.

EDDIE core finds the files through the installed package, because its processes, such as the Celery worker, do not run
from this repository's directory. This module only fixes which package that is, so that the plugin's code does not
have to repeat its own name on every call.
"""

from functools import partial
import pathlib

from eddie.package_files import package_path as _package_path

package_path = partial(_package_path, "eddie_floodresilience")
"""
Get the absolute path of a file that ships inside this plugin, wherever the process is running from.

This is `eddie.package_files.package_path(package, relative_path)` with the package fixed to `eddie_floodresilience`,
so it takes the relative path alone, as `package_path(relative_path: pathlib.Path) -> pathlib.Path`.
For example, `package_path(Path("flood_model/templates/viridis_raster.sld"))` is the path of that file in the installed
plugin package. It is not checked that the file exists.
It raises a `ValueError` if the path is absolute or leaves the package with "..", as the core function does.
"""


def static_files_directory() -> pathlib.Path:
    """
    Get the directory of the static files that this plugin serves in GeoServer: the vector files, rasters and styles
    in `src/static/geo` of this repository.

    These files are beside the package and not inside it, because they are large and are not part of the plugin's
    code. So they exist only where the plugin runs from its repository, as in an editable install (`pip install -e .`).
    A regular install does not contain them, and then the returned directory does not exist.

    Returns
    -------
    pathlib.Path
        The absolute path of the directory, wherever the process is running from. It is not checked that it exists.
    """
    return package_path(pathlib.Path(".")).parent / "static" / "geo"

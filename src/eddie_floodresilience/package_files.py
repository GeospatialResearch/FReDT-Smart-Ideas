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
Find the data files that ship inside this package, such as templates and instructions.

They are found through the installed package and not the current working directory. A plugin runs inside EDDIE core's
processes, such as its Celery worker, whose working directory is core's and not this repository's.
"""

import importlib.resources
import pathlib


def package_path(relative_path: pathlib.Path) -> pathlib.Path:
    """
    Get the path of a file that ships inside this package.
    This needs the package to be installed on the filesystem, as pip does, and not inside a zip file.

    Parameters
    ----------
    relative_path : pathlib.Path
        The path of the file relative to this package, e.g. Path("flood_model/templates/viridis_raster.sld").

    Returns
    -------
    pathlib.Path
        The path of the file in the installed package. It is not checked that the file exists.

    Raises
    ------
    ValueError
        If the path is absolute, or leaves the package with "..".
    """
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Expected a path relative to the package, without '..', but got '{relative_path}'.")
    return pathlib.Path(importlib.resources.files(__package__)) / relative_path

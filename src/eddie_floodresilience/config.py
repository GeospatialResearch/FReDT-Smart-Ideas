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

"""Collection of utils that are used for system and environment configuration."""

import pathlib

from eddie.config import EnvVariable as EnvVarBase


class EnvVariable(EnvVarBase):  # pylint: disable=too-few-public-methods
    """Encapsulates all environment variable fetching, ensuring proper defaults and types."""

    NIWA_API_KEY = EnvVarBase._get_env_variable("NIWA_API_KEY")

    DATA_DIR = pathlib.Path(EnvVarBase._get_env_variable("DATA_DIR")).resolve()
    DATA_DIR_MODEL_OUTPUT = pathlib.Path(EnvVarBase._get_env_variable("DATA_DIR_MODEL_OUTPUT")).resolve()
    FLOOD_MODEL_DIR = pathlib.Path(EnvVarBase._get_env_variable("FLOOD_MODEL_DIR")).resolve()

    HYDRO_COMBINATION_PATH_MATAURA = (
        pathlib.Path(EnvVarBase._get_env_variable("HYDRO_COMBINATION_PATH")) / "mataura"
    ).resolve()
    HYDRO_COMBINATION_PATH_WHIRINAKI = (
        pathlib.Path(EnvVarBase._get_env_variable("HYDRO_COMBINATION_PATH")) / "whirinaki"
    ).resolve()
    HYDRO_COMBINATION_PATH_RIVERTON = (
        pathlib.Path(EnvVarBase._get_env_variable("HYDRO_COMBINATION_PATH")) / "riverton"
    ).resolve()
    HYDRO_COMBINATION_PATH_OTAUTAU = (
        pathlib.Path(EnvVarBase._get_env_variable("HYDRO_COMBINATION_PATH")) / "otautau"
    ).resolve()
    HYDROMT_PATH = pathlib.Path(EnvVarBase._get_env_variable("HYDROMT_PATH")).resolve()
    PRECIPITATION_PATH = pathlib.Path(EnvVarBase._get_env_variable("PRECIPITATION_PATH")).resolve()

    IS_GEOSERVER_ACTIVE = EnvVarBase._get_bool_env_variable("IS_GEOSERVER_ACTIVE", True)

    # Where browsers reach the backend when there is no ingress. In a cloud environment there is no port, because it
    # comes from using https.
    BACKEND_HOST = EnvVarBase._get_env_variable("BACKEND_HOST")
    BACKEND_PORT = EnvVarBase._get_env_variable("BACKEND_PORT", allow_empty=True)

    # NewZealidar config that we must ensure have values.
    _LIDAR_DIR = EnvVarBase._get_env_variable("LIDAR_DIR")
    _DEM_DIR = EnvVarBase._get_env_variable("DEM_DIR")
    _LAND_FILE = EnvVarBase._get_env_variable("LAND_FILE", allow_empty=True)
    _INSTRUCTIONS_FILE = EnvVarBase._get_env_variable("INSTRUCTIONS_FILE")


def geoserver_public_url() -> str:
    """
    Get the address that browsers use to reach GeoServer, for the links in the catalogue and in WPS responses.
    Behind an ingress that is the twin's one public origin, and otherwise GeoServer's own host and port.
    This is not the address the backend and workers use to call GeoServer, which is GEOSERVER_INTERNAL_HOST.

    Returns
    -------
    str
        The public address of GeoServer without a trailing slash. Add "/geoserver" to it to reach GeoServer.
    """
    if EnvVariable.EDDIE_PUBLIC_URL:
        return EnvVariable.EDDIE_PUBLIC_URL
    return f"{EnvVariable.GEOSERVER_HOST}:{EnvVariable.GEOSERVER_PORT}"


def backend_public_url() -> str:
    """
    Get the address that browsers use to reach the backend, for the links in the catalogue and in WPS responses.
    Behind an ingress the backend is served under "/api" of the twin's one public origin. Otherwise it is the
    backend's own host and, if there is one, port. This follows the backend entrypoint of EDDIE core.

    Returns
    -------
    str
        The public address of the backend without a trailing slash.
    """
    if EnvVariable.EDDIE_PUBLIC_URL:
        return f"{EnvVariable.EDDIE_PUBLIC_URL}/api"
    if EnvVariable.BACKEND_PORT:
        return f"{EnvVariable.BACKEND_HOST}:{EnvVariable.BACKEND_PORT}"
    return EnvVariable.BACKEND_HOST

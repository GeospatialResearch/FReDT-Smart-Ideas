# Copyright © 2021-2025 Geospatial Research Institute Toi Hangarau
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

# Main Dockerfile for setting up services defined in docker-compose.yml.

FROM continuumio/miniconda3:23.10.0-1 AS build
# Miniconda layer for building conda environment
WORKDIR /app

# Install mamba for faster conda solves
RUN conda install -c conda-forge mamba

# Create Conda environment
COPY environment.yml .
RUN mamba env create -f environment.yml

# Make RUN commands use the new environment:
SHELL ["conda", "run", "-n", "fredt", "/bin/bash", "-c"]

# EDDIE core takes its version from git tags using setuptools-scm. In the image there is no git history to read,
# because the .git of the lib/eddie submodule is only a pointer to the parent repository's .git directory.
# So the version is given explicitly. Optionally pass the real one as a PEP 440 version, for example:
#   docker compose build --build-arg EDDIE_VERSION=5.0.0rc1
ARG EDDIE_VERSION=0.0.0+unknown
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_EDDIE=${EDDIE_VERSION}

COPY lib/ lib

RUN <<EOF
    pip install lib/eddie
    # Export conda environment
    echo "Check GeoFabrics is installed to test environment"
    python -c "import geofabrics"
    echo "Packaging conda environment - fredt"
    # Pack conda environment to be shared to runtime image
    # Pack current conda environment to temporary tarball
    conda-pack --ignore-missing-files -n fredt -o /tmp/env.tar
    mkdir /venv
    cd /venv
    # Extract tarball to /venv
    tar xf /tmp/env.tar
    rm /tmp/env.tar
    # Cleanup prefixes and create activation scripts
    /venv/bin/conda-unpack
EOF

FROM lparkinson/bg_flood:v1.0 AS runtime
# BG_Flood stage for running the digital twin. Reduces image size significantly if we use a multi-stage build
WORKDIR /app

USER root

# Install health-checker tool that allows us to run commands when checking root endpoint to check if service is available
ADD --chmod=555 https://github.com/gruntwork-io/health-checker/releases/download/v0.0.8/health-checker_linux_amd64 \
 /usr/local/bin/health-checker

RUN <<EOF
    set -ex
    # Install dependencies
    apt-get update
    apt-get install -y --no-install-recommends \
      acl \
      build-essential \
      ca-certificates \
      curl \
      gettext-base \
      libnetcdf-dev \
      libnuma-dev \
      wget

    # Install Julia for running wflow
    curl -fsSL https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-1.12.6-linux-x86_64.tar.gz | tar -xz -C /opt/

    # Cleanup image and remove junk
    rm -fr /var/lib/apt/lists/*
    # Remove unused packages. Keep curl for health checking in docker-compose
    apt-get purge -y ca-certificates

    # Create stored data dir inside image, in case it does not get mounted (such as when deploying on AWS)
    mkdir /stored_data
    # Allow permissions for nonroot user
    setfacl -R -d -m u:nonroot:rwx /stored_data
    setfacl -R -m u:nonroot:rwx /stored_data
    # Create geoserver shared directory
    mkdir /stored_data/geoserver

    # Create PyWPS required logging and output directories
    for NEW_DIRECTORY in "outputs" "workdir" "logs"
    do
        mkdir "$NEW_DIRECTORY"
        setfacl -R -d -m u:nonroot:rwx "$NEW_DIRECTORY"
        setfacl -R -m u:nonroot:rwx "$NEW_DIRECTORY"
    done
EOF

ENV PATH="/opt/julia-1.12.6/bin:$PATH"
ENV JULIA_DEPOT_PATH="/opt/julia"

# Install Julia package Wflow
RUN julia -e 'using Pkg; Pkg.update(); Pkg.add(name="Wflow", version="1.0.4")'

# Copy python virtual environment from build layer
COPY --chown=root:root --chmod=655 --from=build /venv /venv

# Install this plugin so the core finds it through its "eddie.plugins" entry point.
# Here, not in the build stage, so a code change doesn't repack the whole environment.
COPY pyproject.toml README.md LICENSE ./
COPY src/eddie_floodresilience src/eddie_floodresilience/
RUN <<EOF
  set -ex
  source /venv/bin/activate
  pip install --no-deps --no-cache-dir .
  # download whitebox binaries
  python -c "from whitebox.whitebox_tools import WhiteboxTools; wbt = WhiteboxTools()"
EOF

# Copy source files and essential runtime files
COPY --chown=root:root --chmod=444 selected_polygon.geojson .
COPY --chown=nonroot:nonroot --chmod=644 instructions.json .
COPY --chown=root:root --chmod=555 src src/
COPY --chown=nonroot:nonroot --chmod=644 src/pywps.cfg src/

USER nonroot

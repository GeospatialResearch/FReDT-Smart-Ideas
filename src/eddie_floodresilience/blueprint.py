"""
Endpoints for the Flood Resilience Digital Twin.
EDDIE core owns the Flask app, the WPS service (see processes.py) and CORS, so none of those are created here.
"""
import os
import pathlib
from http.client import OK

from flask import Blueprint, Response, make_response

from eddie.check_celery_alive import check_celery_alive
from eddie_floodresilience import tasks

os.environ.pop("Path", None)

blueprint = Blueprint('eddie_floodresilience', __name__)

# Create the PyWPS working directories configured in src/pywps.cfg, which core's WPS service reads
for working_dir in ["workdir", "outputs", "logs"]:
    path = pathlib.Path("./tmp/pywps") / working_dir
    path.mkdir(exist_ok=True, parents=True)


@blueprint.route('/hydrographs/scenarios/<int:scenario_id>/features/<string:feature_id>')
@check_celery_alive
def retrieve_hydrograph(scenario_id: int, feature_id: str) -> Response:
    """
    Find hydrograph data for the given scenario and feature as CSV format.

    Parameters
    ----------
    scenario_id: str
        The flood model output ID to find query hydrograph data for.
    feature_id: str
        The FID of the specific injection point to query hydrograph data for.

    Returns
    -------
    Response
        Response with body containing hydrograph data in CSV format.
    """
    get_hydrograph_task = tasks.read_hydrograph_data.delay(scenario_id, feature_id)
    hydrograph_data = get_hydrograph_task.get()

    response = make_response(hydrograph_data, OK)
    response.content_type = "text/csv"
    return response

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

"""Tests for how the flood scenario WPS processes use the EDDIE core result cache."""

import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from kombu.exceptions import OperationalError
from pywps.app.exceptions import ProcessError

from eddie_floodresilience import hydrological_and_hydrodynamic_service as hh_service
from eddie_floodresilience import processes, tasks

# The identifier of a process once EDDIE core has namespaced it with the plugin's entry point name.
PROCESS_ID = "floodresilience.mataura2020baseline"
CACHE_PARAMETERS = {"location_geojson": None, "channel_geojson": None}


class ProcessesTest(unittest.TestCase):
    """Tests for the processes contributed to EDDIE core."""

    def test_contributes_all_scenario_processes_with_unique_identifiers(self):
        identifiers = [process.identifier for process in processes.processes]
        self.assertEqual(7, len(identifiers))
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_identifiers_are_not_namespaced_by_the_plugin(self):
        # EDDIE core adds the "<plugin>." prefix, doing it here too would make the cache process_id wrong.
        for process in processes.processes:
            self.assertNotIn(".", process.identifier)

    def test_no_process_opts_in_to_spatial_containment(self):
        # These processes model fixed catchments, so a cached result must only match an identical area.
        for process in processes.processes:
            self.assertFalse(process.supports_spatial_containment, process.identifier)


class HandlerCachingTest(unittest.TestCase):
    """Tests for the cache check made by the process handler before it runs a model."""

    def setUp(self):
        self.task = mock.MagicMock()
        self.check_cache = mock.patch.object(tasks, "check_cache").start()
        self.cache_results = mock.patch.object(tasks, "cache_results").start()
        self.ensure_workers_active = mock.patch.object(tasks, "ensure_workers_active").start()
        # The catalogue entries are not under test, and need a database, so replace them.
        for catalog_function in ["landcover_catalog", "catchment_boundary_catalog", "flood_depth_catalog",
                                 "hydrograph_injection_point_catalog", "building_flood_status_catalog"]:
            mock.patch.object(hh_service, catalog_function, return_value={}).start()
        self.addCleanup(mock.patch.stopall)
        self.handler = hh_service.handler_for_task(self.task, mock.MagicMock(), hh_service.InputType.BASELINE)
        self.request = SimpleNamespace(identifier=PROCESS_ID, inputs={})
        self.response = mock.MagicMock()

    def test_cache_miss_runs_the_model_and_caches_the_result_by_process_id(self):
        self.check_cache.delay.return_value.get.return_value = None
        self.task.delay.return_value.get.return_value = 7

        self.handler(self.request, self.response)

        self.check_cache.delay.assert_called_once_with(PROCESS_ID, CACHE_PARAMETERS)
        self.task.delay.assert_called_once_with(None, None)
        self.cache_results.delay.assert_called_once_with(7, PROCESS_ID, CACHE_PARAMETERS)

    def test_cache_hit_reuses_the_model_without_running_or_caching_again(self):
        self.check_cache.delay.return_value.get.return_value = 5

        self.handler(self.request, self.response)

        self.task.delay.assert_not_called()
        self.cache_results.delay.assert_not_called()

    def test_cache_parameters_do_not_include_the_celery_task_name(self):
        self.check_cache.delay.return_value.get.return_value = 5

        self.handler(self.request, self.response)

        _process_id, cache_parameters = self.check_cache.delay.call_args.args
        self.assertNotIn("task", cache_parameters)

    def test_checks_for_workers_before_sending_any_task(self):
        calls = mock.MagicMock()
        calls.attach_mock(self.ensure_workers_active, "ensure_workers_active")
        calls.attach_mock(self.check_cache, "check_cache")
        self.check_cache.delay.return_value.get.return_value = 5

        self.handler(self.request, self.response)

        self.assertEqual("ensure_workers_active", calls.mock_calls[0][0])

    def test_no_worker_stops_the_process_before_any_task_is_sent(self):
        self.ensure_workers_active.side_effect = ProcessError("Celery workers not active.")

        with self.assertRaises(ProcessError):
            self.handler(self.request, self.response)

        self.check_cache.delay.assert_not_called()
        self.task.delay.assert_not_called()
        self.cache_results.delay.assert_not_called()


class OnStartupTest(unittest.TestCase):
    """Tests for the base data tasks that the plugin sends when a Celery worker is ready."""

    def setUp(self):
        self.worker = mock.MagicMock()
        # Real signatures and chain, so that what is sent is checked and not only that something was called
        self.worker.app.signature.side_effect = tasks.app.signature
        self.send = mock.patch("celery.canvas._chain.apply_async").start()
        self.addCleanup(mock.patch.stopall)

    def test_sends_one_task_for_each_modelled_area_then_the_static_files_in_a_single_chain(self):
        with mock.patch.object(tasks, "chain", wraps=tasks.chain) as chain:
            tasks.on_startup(self.worker)

        chain.assert_called_once()
        signatures = chain.call_args.args
        self.assertEqual(3, len(signatures))
        self.assertEqual(["eddie.tasks.add_base_data_to_db"] * 2 + [tasks.add_static_files_to_geoserver.name],
                         [signature.task for signature in signatures])
        self.send.assert_called_once()

    def test_every_base_data_task_is_core_add_base_data_to_db_with_the_instructions_file(self):
        with mock.patch.object(tasks, "chain", wraps=tasks.chain) as chain:
            tasks.on_startup(self.worker)

        base_data_signatures = chain.call_args.args[:-1]
        self.assertEqual(2, len(base_data_signatures))
        for signature in base_data_signatures:
            self.assertEqual("eddie.tasks.add_base_data_to_db", signature.task)
            wkt, instructions_path = signature.args
            self.assertTrue(wkt.startswith("POLYGON"))
            self.assertTrue(instructions_path.endswith("static_boundary_instructions.json"))

    def test_the_static_files_task_takes_no_arguments(self):
        with mock.patch.object(tasks, "chain", wraps=tasks.chain) as chain:
            tasks.on_startup(self.worker)

        static_files_signature = chain.call_args.args[-1]
        self.assertEqual((), tuple(static_files_signature.args))

    def test_tasks_ignore_the_result_of_the_task_before_them(self):
        # A task in a chain is otherwise given the previous result as an extra first argument, which this one rejects.
        with mock.patch.object(tasks, "chain", wraps=tasks.chain) as chain:
            tasks.on_startup(self.worker)

        for signature in chain.call_args.args:
            self.assertTrue(signature.immutable)

    def test_each_modelled_area_is_sent_once(self):
        with mock.patch.object(tasks, "chain", wraps=tasks.chain) as chain:
            tasks.on_startup(self.worker)

        areas = [signature.args[0] for signature in chain.call_args.args[:-1]]
        self.assertEqual(len(areas), len(set(areas)))
        self.assertEqual(
            [tasks.catchment_wkt_in_wgs84(tasks.MATAURA_AOI_BOUNDARY),
             tasks.catchment_wkt_in_wgs84(tasks.WHIRINAKI_AOI_BOUNDARY)],
            areas
        )

    def test_the_handler_is_connected_to_the_worker_ready_signal_once(self):
        from celery import signals  # pylint: disable=import-outside-toplevel
        receivers = [receiver() if callable(receiver) else receiver for _, receiver in signals.worker_ready.receivers]
        ours = [receiver for receiver in receivers if getattr(receiver, "__name__", "") == "on_startup"
                and receiver.__module__ == tasks.__name__]
        self.assertEqual(1, len(ours))


class EnsureWorkersActiveTest(unittest.TestCase):
    """Tests for ensure_workers_active, which replaces the check that EDDIE core makes on its own endpoints."""

    def test_a_worker_answering_the_ping_is_accepted(self):
        with mock.patch.object(tasks.app.control, "ping", return_value=[{"worker@host": {"ok": "pong"}}]):
            tasks.ensure_workers_active()

    def test_no_worker_answering_the_ping_is_an_error(self):
        with mock.patch.object(tasks.app.control, "ping", return_value=[]), \
                self.assertLogs(level="WARNING") as logs:
            with self.assertRaises(ProcessError):
                tasks.ensure_workers_active()

        self.assertIn("Celery workers not active", logs.output[0])

    def test_an_unreachable_message_broker_is_an_error(self):
        with mock.patch.object(tasks.app.control, "ping", side_effect=OperationalError("broker down")):
            with self.assertRaises(ProcessError):
                tasks.ensure_workers_active()

    def test_the_error_message_reaches_the_client_as_written(self):
        # PyWPS reduces a ProcessError message to a few allowed characters, so check that it survives that.
        with mock.patch.object(tasks.app.control, "ping", return_value=[]):
            with self.assertRaises(ProcessError) as raised:
                tasks.ensure_workers_active()

        self.assertIn("Celery workers not active", raised.exception.message)
        self.assertNotEqual(ProcessError.default_msg, raised.exception.message)


class AddStaticFilesToGeoserverTest(unittest.TestCase):
    """Tests for the task that serves this plugin's static files, which EDDIE core only finds from one directory."""

    def setUp(self):
        self.engine = mock.MagicMock()
        self.serve = mock.patch.object(tasks.data_to_db, "serve_static_files").start()
        mock.patch.object(tasks.setup_environment, "get_database", return_value=self.engine).start()
        self.addCleanup(mock.patch.stopall)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def _use_directory(self, directory: pathlib.Path):
        return mock.patch.object(tasks, "static_files_directory", return_value=directory)

    def test_serves_the_plugins_directory_wherever_the_worker_runs_from(self):
        plugin_directory = pathlib.Path(self.directory.name) / "static" / "geo"
        plugin_directory.mkdir(parents=True)

        with self._use_directory(plugin_directory):
            tasks.add_static_files_to_geoserver()

        self.serve.assert_called_once_with(self.engine.connect.return_value.__enter__.return_value, plugin_directory)

    def test_does_not_serve_again_when_core_already_serves_the_same_directory(self):
        # A worker run from the repository root: core's relative directory is the plugin's directory.
        with self._use_directory(tasks.CORE_STATIC_FILES_DIRECTORY.resolve()):
            tasks.add_static_files_to_geoserver()

        self.serve.assert_not_called()

    def test_a_missing_directory_is_a_warning_and_not_an_error(self):
        # A regular install does not contain the static files.
        missing = pathlib.Path(self.directory.name) / "not_there"

        with self._use_directory(missing), self.assertLogs(tasks.log, level="WARNING") as logs:
            tasks.add_static_files_to_geoserver()

        self.serve.assert_not_called()
        self.assertIn("does not exist", logs.output[0])

    def test_the_task_is_registered_with_the_celery_app(self):
        self.assertIn(tasks.add_static_files_to_geoserver.name, tasks.app.tasks)


class CacheTasksTest(unittest.TestCase):
    """Tests for the celery tasks that wrap the EDDIE core cache."""

    def test_check_cache_returns_none_on_cache_miss(self):
        with mock.patch.object(tasks, "find_cached_result", return_value=None) as find_cached_result:
            result = tasks.check_cache(PROCESS_ID, CACHE_PARAMETERS)

        self.assertIsNone(result)
        # No area of interest is passed, so only an identical process and parameters match.
        find_cached_result.assert_called_once_with(PROCESS_ID, CACHE_PARAMETERS)

    def test_check_cache_converts_the_stored_text_id_back_to_an_integer_model_id(self):
        with mock.patch.object(tasks, "find_cached_result", return_value="42"):
            result = tasks.check_cache(PROCESS_ID, CACHE_PARAMETERS)

        self.assertEqual(42, result)
        self.assertIsInstance(result, int)

    def test_cache_results_stores_the_model_id_as_text_and_returns_it_unchanged(self):
        with mock.patch.object(tasks, "store_cached_result") as store_cached_result:
            result = tasks.cache_results(42, PROCESS_ID, CACHE_PARAMETERS)

        self.assertEqual(42, result)
        store_cached_result.assert_called_once_with(PROCESS_ID, CACHE_PARAMETERS, "42")


if __name__ == "__main__":
    unittest.main()

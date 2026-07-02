#!/usr/bin/env python
# coding: utf-8
"""
Tests for HicDataToolkit — the chat-facing tool wrapper around the HIC
mining pipeline's Postgres repository and batch-run subprocess trigger.
"""

from unittest.mock import ANY, MagicMock, patch

from cs_copilot.pipelines.hic_mining.config import HicConfigError
from cs_copilot.tools.databases.hic_mining import (
    HicDataToolkit,
    _hic_mining_process_alive,
    _log_indicates_completion,
    _pid_alive,
    _tail_log_error,
)


class TestToolkitRegistration:
    def test_registers_expected_tools(self):
        toolkit = HicDataToolkit()
        assert set(toolkit.functions.keys()) == {
            "query_hic_measurements",
            "get_nanobody_info",
            "get_pipeline_status",
            "list_processed_papers",
            "trigger_hic_mining_run",
            "get_hic_mining_job_status",
            "export_references",
        }


class TestPidAlive:
    def test_false_for_none(self):
        assert _pid_alive(None) is False

    def test_true_for_current_process(self):
        import os

        assert _pid_alive(os.getpid()) is True

    def test_false_for_nonexistent_pid(self):
        # A pid extremely unlikely to exist.
        assert _pid_alive(2**30) is False


class TestHicMiningProcessAlive:
    """Regression coverage for the PID-reuse bug: a bare os.kill(pid, 0)
    liveness check can't tell the difference between "our subprocess is
    still running" and "the pid was reused by something else after our
    subprocess exited" — which is exactly what made a crashed job look
    like it was still running."""

    def test_false_for_none(self):
        assert _hic_mining_process_alive(None) is False

    def test_false_when_pid_not_alive_at_all(self):
        assert _hic_mining_process_alive(2**30) is False

    def test_false_when_pid_alive_but_not_our_cmdline(self):
        # The current test process is alive but is NOT running
        # cs_copilot.pipelines.hic_mining.cli — reproduces the PID-reuse case.
        import os

        assert _hic_mining_process_alive(os.getpid()) is False

    def test_true_when_cmdline_matches(self):
        with (
            patch("cs_copilot.tools.databases.hic_mining._pid_alive", return_value=True),
            patch("builtins.open", return_value=_FakeCmdlineFile()),
        ):
            assert _hic_mining_process_alive(123) is True


class _FakeCmdlineFile:
    def read(self):
        return b"python\x00-m\x00cs_copilot.pipelines.hic_mining.cli\x00--limit\x005\x00"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestTailLogError:
    def test_none_when_no_path(self):
        assert _tail_log_error(None) is None

    def test_none_when_file_missing(self):
        assert _tail_log_error("/nonexistent/path.log") is None

    def test_returns_last_lines(self, tmp_path):
        log_path = tmp_path / "job.log"
        log_path.write_text("\n".join(f"line {i}" for i in range(50)))
        result = _tail_log_error(str(log_path), max_lines=3)
        assert result == "line 47\nline 48\nline 49"


class TestLogIndicatesCompletion:
    def test_false_when_no_path(self):
        assert _log_indicates_completion(None) is False

    def test_false_when_file_missing(self):
        assert _log_indicates_completion("/nonexistent/path.log") is False

    def test_true_when_marker_present(self, tmp_path):
        log_path = tmp_path / "job.log"
        log_path.write_text(
            "INFO doing stuff\nINFO __main__: Final status counts: {'pending': 5}\n"
        )
        assert _log_indicates_completion(str(log_path)) is True

    def test_false_when_marker_absent(self, tmp_path):
        log_path = tmp_path / "job.log"
        log_path.write_text("INFO doing stuff\nTraceback ...\nOSError: boom\n")
        assert _log_indicates_completion(str(log_path)) is False


def _toolkit_with_mock_repo(repo: MagicMock) -> HicDataToolkit:
    toolkit = HicDataToolkit()
    toolkit._repo = MagicMock(return_value=repo)
    return toolkit


class TestQueryHicMeasurements:
    def test_returns_error_when_not_configured(self):
        toolkit = HicDataToolkit()
        with patch.object(toolkit, "_repo", side_effect=HicConfigError("no postgres")):
            result = toolkit.query_hic_measurements(plabdab_id="X1")
        assert "error" in result

    def test_returns_measurements_on_success(self):
        repo = MagicMock()
        repo.find_measurements.return_value = [{"measurement_id": 1, "confidence": 0.9}]
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.query_hic_measurements(plabdab_id="X1")

        assert result["count"] == 1
        assert result["measurements"][0]["measurement_id"] == 1
        repo.find_measurements.assert_called_once()


class TestGetNanobodyInfo:
    def test_returns_error_when_not_found(self):
        repo = MagicMock()
        repo.get_nanobody.return_value = None
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.get_nanobody_info("missing")
        assert "error" in result

    def test_returns_nanobody_on_success(self):
        repo = MagicMock()
        repo.get_nanobody.return_value = {"plabdab_id": "X1", "name": "Nb1"}
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.get_nanobody_info("X1")
        assert result["nanobody"]["plabdab_id"] == "X1"


class TestGetPipelineStatus:
    def test_returns_status_counts(self):
        repo = MagicMock()
        repo.status_counts.return_value = {"pending": 5, "extracted": 2}
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.get_pipeline_status()
        assert result["status_counts"] == {"pending": 5, "extracted": 2}


class TestListProcessedPapers:
    def test_returns_papers_regardless_of_status(self):
        repo = MagicMock()
        repo.list_processed_papers.return_value = [
            {"plabdab_id": "X1", "status": "no_fulltext", "source_url": "https://doi.org/10.1/a"},
        ]
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.list_processed_papers()
        assert result["count"] == 1
        assert result["papers"][0]["status"] == "no_fulltext"

    def test_returns_error_for_invalid_status(self):
        repo = MagicMock()
        repo.list_processed_papers.side_effect = ValueError("Invalid processing_state status")
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.list_processed_papers(status="bogus")
        assert "error" in result

    def test_returns_error_when_not_configured(self):
        toolkit = HicDataToolkit()
        with patch.object(toolkit, "_repo", side_effect=HicConfigError("no postgres")):
            result = toolkit.list_processed_papers()
        assert "error" in result


class TestExportReferences:
    def test_returns_error_when_no_documents_match(self):
        repo = MagicMock()
        repo.list_reference_documents.return_value = []
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.export_references(plabdab_id="X1")
        assert "error" in result

    def test_saves_markdown_report_and_returns_file_path(self):
        repo = MagicMock()
        repo.list_reference_documents.return_value = [
            {
                "nanobody_display_name": "Nb1",
                "plabdab_id": "X1",
                "chain_type": "VHH",
                "doi": "10.1/x",
                "oa_status": "gold",
                "source_url": "https://doi.org/10.1/x",
            }
        ]
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining.save_markdown_report",
            return_value="Markdown report saved to S3: `reports/hic_references/x.md`",
        ) as mock_save:
            result = toolkit.export_references(chain_type="VHH")

        assert result["paper_count"] == 1
        assert "file" in result
        mock_save.assert_called_once()
        content = mock_save.call_args.kwargs["content"]
        assert "https://doi.org/10.1/x" in content
        assert "Nb1" in content
        assert mock_save.call_args.kwargs["report_type"] == "hic_references"

    def test_returns_error_when_not_configured(self):
        toolkit = HicDataToolkit()
        with patch.object(toolkit, "_repo", side_effect=HicConfigError("no postgres")):
            result = toolkit.export_references()
        assert "error" in result

    def test_renders_no_link_available_when_source_url_missing(self):
        repo = MagicMock()
        repo.list_reference_documents.return_value = [
            {
                "nanobody_display_name": "Nb1",
                "plabdab_id": "X1",
                "chain_type": "VHH",
                "doi": None,
                "oa_status": None,
                "source_url": None,
            }
        ]
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining.save_markdown_report", return_value="path"
        ) as mock_save:
            toolkit.export_references()

        content = mock_save.call_args.kwargs["content"]
        assert "no link available" in content


class TestTriggerHicMiningRun:
    def test_returns_error_without_postgres_config(self):
        toolkit = HicDataToolkit()
        with patch("cs_copilot.tools.databases.hic_mining.HicConfig.from_env") as mock_from_env:
            mock_from_env.return_value.require_postgres.side_effect = HicConfigError("missing pg")
            result = toolkit.trigger_hic_mining_run(limit=5)
        assert "error" in result

    def test_refuses_duplicate_when_job_already_running(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = {"job_id": "hic_existing", "pid": 999999999}
        toolkit = _toolkit_with_mock_repo(repo)

        with (
            patch("cs_copilot.tools.databases.hic_mining.HicConfig.from_env") as mock_from_env,
            patch(
                "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive",
                return_value=True,
            ),
        ):
            mock_from_env.return_value.require_postgres.return_value = None
            mock_from_env.return_value.require_contact_email.return_value = None

            result = toolkit.trigger_hic_mining_run(limit=5)

        assert result["already_running"] is True
        assert result["job_id"] == "hic_existing"
        repo.create_job.assert_not_called()

    def test_spawns_detached_subprocess_and_creates_job(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = None
        toolkit = _toolkit_with_mock_repo(repo)

        fake_config = MagicMock()
        fake_config.cache_dir = tmp_path
        fake_config.require_postgres.return_value = None
        fake_config.require_contact_email.return_value = None

        fake_proc = MagicMock()
        fake_proc.pid = 4242

        with (
            patch(
                "cs_copilot.tools.databases.hic_mining.HicConfig.from_env", return_value=fake_config
            ),
            patch(
                "cs_copilot.tools.databases.hic_mining.subprocess.Popen", return_value=fake_proc
            ) as mock_popen,
        ):
            result = toolkit.trigger_hic_mining_run(limit=7, source_type="doi")

        assert result["status"] == "running"
        assert "job_id" in result
        repo.create_job.assert_called_once()
        call_kwargs = repo.create_job.call_args
        assert call_kwargs.kwargs["pid"] == 4242
        assert call_kwargs.kwargs["args"] == {"limit": 7, "source_type": "doi", "chain_type": None}

        cmd = mock_popen.call_args[0][0]
        assert "--limit" in cmd and "7" in cmd
        assert "--source-type" in cmd and "doi" in cmd
        assert mock_popen.call_args.kwargs["start_new_session"] is True

    def test_passes_chain_type_through_to_subprocess_and_job(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = None
        toolkit = _toolkit_with_mock_repo(repo)

        fake_config = MagicMock()
        fake_config.cache_dir = tmp_path
        fake_config.require_postgres.return_value = None
        fake_config.require_contact_email.return_value = None

        fake_proc = MagicMock()
        fake_proc.pid = 4242

        with (
            patch(
                "cs_copilot.tools.databases.hic_mining.HicConfig.from_env", return_value=fake_config
            ),
            patch(
                "cs_copilot.tools.databases.hic_mining.subprocess.Popen", return_value=fake_proc
            ) as mock_popen,
        ):
            result = toolkit.trigger_hic_mining_run(limit=5, chain_type="VNAR")

        assert result["status"] == "running"
        call_kwargs = repo.create_job.call_args
        assert call_kwargs.kwargs["args"]["chain_type"] == "VNAR"

        cmd = mock_popen.call_args[0][0]
        assert "--chain-type" in cmd and "VNAR" in cmd

    def test_wait_true_blocks_and_returns_completed_results(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = None
        repo.get_job.return_value = {"job_id": "hic_abc", "status": "completed", "error": None}
        repo.status_counts.return_value = {"extracted": 3, "irrelevant": 2}
        toolkit = _toolkit_with_mock_repo(repo)

        fake_config = MagicMock()
        fake_config.cache_dir = tmp_path
        fake_config.require_postgres.return_value = None
        fake_config.require_contact_email.return_value = None

        fake_proc = MagicMock()
        fake_proc.pid = 4242

        with (
            patch(
                "cs_copilot.tools.databases.hic_mining.HicConfig.from_env", return_value=fake_config
            ),
            patch("cs_copilot.tools.databases.hic_mining.subprocess.Popen", return_value=fake_proc),
            patch(
                "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive",
                return_value=False,
            ),
            patch(
                "cs_copilot.tools.databases.hic_mining._log_indicates_completion",
                return_value=True,
            ),
            patch("cs_copilot.tools.databases.hic_mining.time.sleep"),
        ):
            result = toolkit.trigger_hic_mining_run(limit=5, wait=True)

        assert result["status"] == "completed"
        assert result["status_counts"] == {"extracted": 3, "irrelevant": 2}
        repo.update_job_status.assert_called_once_with(result["job_id"], "completed")

    def test_wait_true_returns_failed_on_crash(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = None
        repo.get_job.return_value = {"job_id": "hic_abc", "status": "failed", "error": "boom"}
        repo.status_counts.return_value = {}
        toolkit = _toolkit_with_mock_repo(repo)

        fake_config = MagicMock()
        fake_config.cache_dir = tmp_path
        fake_config.require_postgres.return_value = None
        fake_config.require_contact_email.return_value = None

        fake_proc = MagicMock()
        fake_proc.pid = 4242

        with (
            patch(
                "cs_copilot.tools.databases.hic_mining.HicConfig.from_env", return_value=fake_config
            ),
            patch("cs_copilot.tools.databases.hic_mining.subprocess.Popen", return_value=fake_proc),
            patch(
                "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive",
                return_value=False,
            ),
            patch(
                "cs_copilot.tools.databases.hic_mining._log_indicates_completion",
                return_value=False,
            ),
            patch("cs_copilot.tools.databases.hic_mining.time.sleep"),
        ):
            result = toolkit.trigger_hic_mining_run(limit=5, wait=True)

        assert result["status"] == "failed"
        assert result["error"] == "boom"

    def test_wait_true_returns_running_on_timeout(self, tmp_path):
        repo = MagicMock()
        repo.get_running_job.return_value = None
        toolkit = _toolkit_with_mock_repo(repo)

        fake_config = MagicMock()
        fake_config.cache_dir = tmp_path
        fake_config.require_postgres.return_value = None
        fake_config.require_contact_email.return_value = None

        fake_proc = MagicMock()
        fake_proc.pid = 4242

        with (
            patch(
                "cs_copilot.tools.databases.hic_mining.HicConfig.from_env", return_value=fake_config
            ),
            patch("cs_copilot.tools.databases.hic_mining.subprocess.Popen", return_value=fake_proc),
            patch(
                "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive",
                return_value=True,
            ),
        ):
            result = toolkit.trigger_hic_mining_run(limit=5, wait=True, max_wait_seconds=0)

        assert result["status"] == "running"
        assert "job_id" in result
        repo.update_job_status.assert_not_called()


class TestGetHicMiningJobStatus:
    def test_returns_error_when_job_missing(self):
        repo = MagicMock()
        repo.get_job.return_value = None
        toolkit = _toolkit_with_mock_repo(repo)

        result = toolkit.get_hic_mining_job_status("nope")
        assert "error" in result

    def test_marks_dead_process_as_failed(self):
        repo = MagicMock()
        repo.get_job.side_effect = [
            {"job_id": "hic_abc", "status": "running", "pid": 999999999},
            {"job_id": "hic_abc", "status": "failed", "pid": 999999999, "error": "crashed"},
        ]
        repo.status_counts.return_value = {}
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive", return_value=False
        ):
            result = toolkit.get_hic_mining_job_status("hic_abc")

        repo.update_job_status.assert_called_once_with("hic_abc", "failed", error=ANY)
        assert result["job"]["status"] == "failed"

    def test_leaves_alive_running_job_alone(self):
        repo = MagicMock()
        repo.get_job.return_value = {"job_id": "hic_abc", "status": "running", "pid": 1}
        repo.status_counts.return_value = {"extracted": 3}
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive", return_value=True
        ):
            result = toolkit.get_hic_mining_job_status("hic_abc")

        repo.update_job_status.assert_not_called()
        assert result["job"]["status"] == "running"
        assert result["status_counts"] == {"extracted": 3}

    def test_marks_dead_process_completed_when_log_shows_final_summary(self, tmp_path):
        # Regression test for a real incident: a batch that finished
        # normally (processed every entry, some individually ending in
        # 'failed'/'no_fulltext' — expected pipeline behavior) was
        # misreported as a job-level "failed" crash, purely because the
        # process was no longer alive by the time anyone checked on it.
        log_path = tmp_path / "job.log"
        log_path.write_text(
            "INFO some setup line\n"
            "INFO __main__: Final status counts: {'no_fulltext': 12, 'failed': 168, 'pending': 4639}\n"
            "  failed: 168\n  no_fulltext: 12\n  pending: 4639\n"
        )
        repo = MagicMock()
        repo.get_job.side_effect = [
            {"job_id": "hic_abc", "status": "running", "pid": 999999999, "log_path": str(log_path)},
            {
                "job_id": "hic_abc",
                "status": "completed",
                "pid": 999999999,
                "log_path": str(log_path),
            },
        ]
        repo.status_counts.return_value = {"failed": 168, "no_fulltext": 12, "pending": 4639}
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive", return_value=False
        ):
            result = toolkit.get_hic_mining_job_status("hic_abc")

        repo.update_job_status.assert_called_once_with("hic_abc", "completed")
        assert result["job"]["status"] == "completed"

    def test_marks_dead_process_failed_when_log_has_no_final_summary(self, tmp_path):
        # A dead process with NO completion marker in its log is a genuine
        # mid-run crash, not a normal finish — must still be reported failed.
        log_path = tmp_path / "job.log"
        log_path.write_text(
            "INFO starting up\nTraceback (most recent call last):\n  ...\nOSError: boom\n"
        )
        repo = MagicMock()
        repo.get_job.side_effect = [
            {"job_id": "hic_abc", "status": "running", "pid": 999999999, "log_path": str(log_path)},
            {"job_id": "hic_abc", "status": "failed", "pid": 999999999, "log_path": str(log_path)},
        ]
        repo.status_counts.return_value = {}
        toolkit = _toolkit_with_mock_repo(repo)

        with patch(
            "cs_copilot.tools.databases.hic_mining._hic_mining_process_alive", return_value=False
        ):
            result = toolkit.get_hic_mining_job_status("hic_abc")

        repo.update_job_status.assert_called_once_with("hic_abc", "failed", error=ANY)
        assert result["job"]["status"] == "failed"

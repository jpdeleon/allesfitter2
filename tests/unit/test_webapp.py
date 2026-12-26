from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

from allesfitter.webapp import (
    Workbench,
    WorkbenchDB,
    WorkbenchHTTPServer,
    build_job_command,
    build_prepare_command,
    resolve_workspace,
    serve,
    workspace_lock,
)


@pytest.fixture()
def target(tmp_path: Path) -> dict:
    return {
        "id": 1,
        "name": "TOI-1097",
        "identifier_type": "toi",
        "identifier_value": "1097",
        "data_dir": str(tmp_path / "TOI-1097"),
    }


def test_prepare_command_covers_prepare_script_options(target: dict, tmp_path: Path):
    command = build_prepare_command(
        target,
        {
            "workspace": tmp_path,
            "window_type": "sector",
            "window_value": "12, 13",
            "mission": "tess",
            "pipeline": "qlp",
            "lc_type": "sap",
            "quality": "hard",
            "exptime": "120",
            "sigma": "5",
            "filename": "tess qlp",
            "bandpass": "tess tess",
            "results_dir": "/previous/run",
            "period": "3.14",
            "period_err": "0.01",
            "epoch": "2457000.0",
            "epoch_err": "0.02",
            "duration": "2.5",
            "duration_err": "0.1",
            "depth": "1200",
            "depth_err": "40",
            "interactive": True,
            "update_db": True,
            "overwrite": True,
            "debug": True,
            "lc_only": True,
            "ttv": True,
        },
    )

    assert command[:5] == [sys.executable, "-m", "allesfitter", "prepare", "-toi"]
    assert command.count("--sector") == 2
    assert command.count("--filename") == 2
    assert command.count("--bandpass") == 2
    for flag in (
        "--lc_type",
        "--results_dir",
        "--period",
        "--period-err",
        "--epoch",
        "--epoch-err",
        "--duration",
        "--duration-err",
        "--depth",
        "--depth-err",
        "--interactive",
        "--update_db",
        "--overwrite",
        "--debug",
        "--lc-only",
        "--ttv",
        "-dir",
    ):
        assert flag in command


def test_fit_commands_are_shell_free_and_target_scoped(target: dict, tmp_path: Path):
    command = build_job_command(
        target,
        "optimize",
        {"method": "cmaes", "restarts": 3, "seed": 7, "no_refine": True},
        tmp_path,
    )
    assert command == [
        sys.executable,
        "-m",
        "allesfitter",
        "optimize",
        target["data_dir"],
        "--method",
        "cmaes",
        "--no-refine",
        "--restarts",
        "3",
        "--seed",
        "7",
    ]


def test_database_preserves_targets_and_job_history(tmp_path: Path):
    db_path = tmp_path / "workbench.sqlite3"
    db = WorkbenchDB(db_path)
    created = db.create_target("TOI-1097", "toi", "1097", tmp_path / "TOI-1097")
    job = db.create_job(
        created["id"],
        "prepare",
        ["python", "-m", "allesfitter", "prepare"],
        {"sector": "all"},
        tmp_path,
        tmp_path / "job.log",
    )
    db.update_job(job["id"], status="completed", returncode=0, finished_at="2026-07-17")

    reopened = WorkbenchDB(db_path)
    assert reopened.list_targets()[0]["job_count"] == 1
    persisted = reopened.list_jobs(created["id"])[0]
    assert persisted["status"] == "completed"
    assert persisted["command"][-1] == "prepare"
    assert persisted["options"] == {"sector": "all"}


def test_workbench_rejects_target_path_escape(tmp_path: Path):
    app = Workbench(tmp_path / "workspace")
    created = app.create_target(
        {"name": "HD 209458", "identifier_type": "name", "identifier_value": "HD 209458"}
    )
    with pytest.raises(ValueError, match="leaves the target directory"):
        app.target_path(created["id"], "../workbench.sqlite3")


def test_static_manifest_data_is_json_serializable(tmp_path: Path):
    app = Workbench(tmp_path / "workspace")
    app.create_target({"name": "TIC-1", "identifier_type": "tic", "identifier_value": "1"})
    json.dumps(app.state())


def test_workspace_defaults_to_the_shared_results_root():
    """Without --workspace the GUI collects targets and results in ~/ql/allesfitter."""
    from allesfitter.results import DEFAULT_OUTPUT_BASE

    assert resolve_workspace(None) == DEFAULT_OUTPUT_BASE
    assert resolve_workspace("") == DEFAULT_OUTPUT_BASE


def test_explicit_workspace_overrides_the_default(tmp_path: Path):
    assert resolve_workspace(tmp_path / "workspace") == tmp_path / "workspace"
    assert resolve_workspace("~/somewhere") == Path.home() / "somewhere"


def test_workbench_runner_keeps_results_inside_workspace(tmp_path: Path, monkeypatch):
    """The GUI routes results next to each target's data via ALLESFITTER_RESULTS_DIR."""
    from allesfitter.results import results_directory

    # Even when the ambient default points elsewhere, the workbench overrides it.
    monkeypatch.setenv("ALLESFITTER_RESULTS_DIR", str(tmp_path / "elsewhere"))
    app = Workbench(tmp_path / "workspace")
    created = app.create_target(
        {"name": "TOI-1097", "identifier_type": "name", "identifier_value": "TOI-1097"}
    )
    data_dir = Path(app.db.get_target(created["id"])["data_dir"])

    with monkeypatch.context() as ctx:
        ctx.setenv("ALLESFITTER_RESULTS_DIR", str(app.runner.workspace))
        mcmc = Path(results_directory(data_dir, "mcmc"))

    assert app.runner.workspace == app.workspace
    assert mcmc == data_dir / "mcmc_results"


def _create(app: Workbench, identifier_type: str, value: str) -> dict:
    return app.create_target({"identifier_type": identifier_type, "identifier_value": value})


def test_targets_cannot_share_a_data_directory(tmp_path: Path):
    app = Workbench(tmp_path)
    _create(app, "toi", "1234")

    with pytest.raises(ValueError, match="already used by target 'TOI-1234'"):
        _create(app, "name", "TOI-1234")

    assert len(app.db.list_targets()) == 1


def test_deleting_a_target_keeps_a_directory_shared_by_an_older_entry(tmp_path: Path):
    """Workspaces created before the uniqueness check can still hold such pairs."""
    app = Workbench(tmp_path)
    first = _create(app, "toi", "1234")
    data_dir = Path(first["data_dir"])
    data_dir.mkdir()
    second = app.db.create_target("TOI-1234", "name", "TOI-1234", data_dir)

    app.delete_target(second["id"])
    assert data_dir.exists()

    app.delete_target(first["id"])
    assert not data_dir.exists()


@pytest.mark.parametrize("status", ["queued", "running"])
def test_target_with_active_job_cannot_be_deleted(tmp_path: Path, status: str):
    app = Workbench(tmp_path)
    target = _create(app, "toi", "1234")
    Path(target["data_dir"]).mkdir()
    job = app.db.create_job(target["id"], "prepare", ["true"], {}, tmp_path, tmp_path / "log")
    app.db.update_job(job["id"], status=status)

    with pytest.raises(ValueError, match="Cancel"):
        app.delete_target(target["id"])
    assert Path(target["data_dir"]).exists()

    app.db.update_job(job["id"], status="cancelled")
    app.delete_target(target["id"])
    assert not Path(target["data_dir"]).exists()


def _run_in_thread(fn, *args, name: str | None = None) -> tuple[threading.Thread, dict]:
    outcome: dict = {}

    def target() -> None:
        try:
            outcome["result"] = fn(*args)
        except Exception as exc:  # surfaced through `outcome` to the test
            outcome["error"] = exc

    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    return thread, outcome


def test_job_cannot_be_queued_while_its_target_is_being_deleted(tmp_path: Path, monkeypatch):
    """Pause deletion right after its active-job check and queue a job for the
    same target: the job must not be created and then silently deleted."""
    app = Workbench(tmp_path)
    target = _create(app, "toi", "1234")
    Path(target["data_dir"]).mkdir()
    monkeypatch.setattr(app.runner, "start", lambda job_id: None)

    checked, release = threading.Event(), threading.Event()
    deleter_name = "deleter"
    list_jobs = app.db.list_jobs

    def paused_list_jobs(*args, **kwargs):
        jobs = list_jobs(*args, **kwargs)
        if threading.current_thread().name == deleter_name:
            checked.set()
            release.wait(timeout=5)
        return jobs

    monkeypatch.setattr(app.db, "list_jobs", paused_list_jobs)

    deleter, deleted = _run_in_thread(app.delete_target, target["id"], name=deleter_name)
    if not checked.wait(timeout=5):
        pytest.fail("deletion never reached its active-job check")
    creator, created = _run_in_thread(app.create_job, {"target_id": target["id"]})
    creator.join(timeout=0.3)
    release.set()
    deleter.join(timeout=5)
    creator.join(timeout=5)

    assert "error" not in deleted
    assert isinstance(created.get("error"), KeyError)
    assert app.db.list_targets() == []
    assert app.db.list_jobs() == []


def test_concurrent_targets_cannot_claim_the_same_directory(tmp_path: Path, monkeypatch):
    """Two creations resolving to one directory must not both pass the
    collision check before either inserts."""
    app = Workbench(tmp_path)
    both_checked = threading.Barrier(2, timeout=0.5)
    targets_using = app._targets_using

    def paused_targets_using(data_dir):
        found = targets_using(data_dir)
        try:
            both_checked.wait()
        except threading.BrokenBarrierError:
            pass  # the other request is (correctly) blocked behind this one
        return found

    monkeypatch.setattr(app, "_targets_using", paused_targets_using)

    first, first_out = _run_in_thread(_create, app, "toi", "1234")
    second, second_out = _run_in_thread(_create, app, "name", "TOI-1234")
    first.join(timeout=5)
    second.join(timeout=5)

    errors = [o["error"] for o in (first_out, second_out) if "error" in o]
    assert len(errors) == 1
    assert "already used by target" in str(errors[0])
    assert len(app.db.list_targets()) == 1


def test_second_workbench_on_the_same_workspace_is_refused(tmp_path: Path):
    with workspace_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already open"):
            serve(port=0, workspace=tmp_path)

    with workspace_lock(tmp_path):
        pass


@pytest.fixture()
def server(tmp_path: Path):
    instance = WorkbenchHTTPServer(("127.0.0.1", 0), Workbench(tmp_path))
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance
    instance.shutdown()
    instance.server_close()
    thread.join()


def _request(server, method: str, path: str, headers: dict, body: str = "") -> int:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers)
        return connection.getresponse().status
    finally:
        connection.close()


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost:1"])
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_cross_origin_writes_are_rejected(server, method: str, origin: str):
    headers = {"Host": "localhost:5100", "Origin": origin}

    assert _request(server, method, "/api/targets", headers, "{}") == 403
    assert server.app.db.list_targets() == []


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_foreign_host_header_is_rejected_on_loopback(server, method: str):
    """DNS rebinding makes Origin and Host agree, so Host itself is checked too."""
    headers = {"Host": "evil.example", "Origin": "http://evil.example"}

    assert _request(server, method, "/api/state", headers) == 403


@pytest.mark.parametrize("host", ["localhost:5100", "127.0.0.1:9999", "[::1]:5100"])
def test_same_origin_requests_work_through_a_forwarded_port(server, host: str):
    body = json.dumps({"identifier_type": "toi", "identifier_value": "1234"})

    assert _request(server, "GET", "/api/state", {"Host": host}) == 200
    headers = {"Host": host, "Origin": f"http://{host}"}
    assert _request(server, "POST", "/api/targets", headers, body) == 201


def test_non_browser_client_without_origin_is_allowed(server):
    body = json.dumps({"identifier_type": "toi", "identifier_value": "1234"})

    assert _request(server, "POST", "/api/targets", {}, body) == 201

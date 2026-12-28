# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for Portal Training Board sync, journal, quota, gating, and TrainingPanel picker UI."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error
import uuid
import threading
from unittest.mock import Mock

import pytest

from lfs_plugins import portal_account, training_sync as ts
from lfs_plugins.portal_account import PortalHTTPError


class _TestClient:
    base_url = "http://127.0.0.1:8000"
    has_credentials = True

    def close(self):
        pass

    def check_availability(self):
        return ts.TrainingAvailability(True)

    def list_trainings(self, **kwargs):
        return []

    def ingest_metrics(self, run_id, payload):
        return {"ok": True, "ackedSeq": payload["batchSeq"]}


class _FakeHTTPResponse:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_sync_journal_roundtrip_and_resume_recommendation(tmp_path):
    journal = ts.TrainingSyncJournal(tmp_path / "journal.json")
    entry = ts.JournalRunEntry(
        portal_origin="https://portal.lichtfeld.io",
        portal_training_id="11111111-1111-4111-8111-111111111111",
        portal_training_title="Bonsai Study",
        portal_training_url="https://portal.lichtfeld.io/training/11111111-1111-4111-8111-111111111111/",
        portal_run_id="22222222-2222-4222-8222-222222222222",
        run_uuid="33333333-3333-4333-8333-333333333333",
        origin_project_uuid="44444444-4444-4444-8444-444444444444",
        dataset_fingerprint="abc123",
        last_acked_seq=7,
        last_step=10000,
        hparams_hash=ts.hparams_digest({"strategy": "mrnf", "iterations": 30000}),
        wal_path=str(tmp_path / "telemetry.wal"),
        wal_offset=4096,
    )
    journal.upsert(entry)

    found_run = journal.find_by_run_uuid(entry.run_uuid, portal_origin="https://portal.lichtfeld.io")
    assert found_run is not None
    assert found_run.portal_run_id == entry.portal_run_id
    assert found_run.last_acked_seq == 7

    # Origin mismatch returns None
    assert journal.find_by_run_uuid(entry.run_uuid, portal_origin="http://127.0.0.1:8000") is None

    # Same HParams + step >= last_step -> continue
    mode, matched = journal.recommend_resume_mode(
        origin_project_uuid=entry.origin_project_uuid,
        resumed_at_step=10000,
        hparams={"strategy": "mrnf", "iterations": 30000},
        portal_origin="https://portal.lichtfeld.io",
    )
    assert mode == "continue"
    assert matched is not None and matched.portal_run_id == entry.portal_run_id

    # Changed HParams -> fork
    mode_changed, _ = journal.recommend_resume_mode(
        origin_project_uuid=entry.origin_project_uuid,
        resumed_at_step=10000,
        hparams={"strategy": "mcmc", "iterations": 30000},
        portal_origin="https://portal.lichtfeld.io",
    )
    assert mode_changed == "fork"

    # Earlier checkpoint step -> fork
    mode_earlier, _ = journal.recommend_resume_mode(
        origin_project_uuid=entry.origin_project_uuid,
        resumed_at_step=5000,
        hparams={"strategy": "mrnf", "iterations": 30000},
        portal_origin="https://portal.lichtfeld.io",
    )
    assert mode_earlier == "fork"

    # Unknown project -> new
    mode_new, none_entry = journal.recommend_resume_mode(
        origin_project_uuid="99999999-9999-4999-8999-999999999999",
        resumed_at_step=1000,
        hparams={"strategy": "mrnf"},
        portal_origin="https://portal.lichtfeld.io",
    )
    assert mode_new == "new"
    assert none_entry is None


def test_client_paying_gating_and_unified_quota(monkeypatch):
    # 1. Paying member -> 200 with unified Gallery quota
    def fake_urlopen_paid(req, timeout=None, **kwargs):
        assert req.get_header("Authorization") == "Bearer lfg_paid_secret"
        payload = {
            "id": "1",
            "username": "Member",
            "quotaBytes": 300 * 1024 * 1024,
            "usedBytes": 120 * 1024 * 1024,
            "reservedBytes": 5 * 1024 * 1024,
            "galleryUsedBytes": 100 * 1024 * 1024,
            "trainingUsedBytes": 20 * 1024 * 1024,
            "trainingReservedBytes": 5 * 1024 * 1024,
            "freeBytes": 175 * 1024 * 1024,
        }
        return _FakeHTTPResponse(200, json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(portal_account, "urlopen", fake_urlopen_paid)
    client = ts.PortalTrainingClient(token="lfg_paid_secret", base_url="http://127.0.0.1:8000")
    avail = client.check_availability()
    assert avail.available is True
    assert avail.quota is not None
    assert avail.quota.quota_bytes == 300 * 1024 * 1024
    assert avail.quota.training_used_bytes == 20 * 1024 * 1024

    # 2. Authenticated non-paying user -> Portal returns 404
    def fake_urlopen_nonpaid(req, timeout=None, **kwargs):
        raise urllib.error.HTTPError(
            req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":"Not found."}')
        )

    monkeypatch.setattr(portal_account, "urlopen", fake_urlopen_nonpaid)
    avail_nonpaid = client.check_availability()
    assert avail_nonpaid.available is False
    assert avail_nonpaid.reason == "paid_required"

    # 3. Quota exceeded -> raises TrainingQuotaExceededError on HTTP 400 code=quota_exceeded
    def fake_urlopen_quota(req, timeout=None, **kwargs):
        body = json.dumps({
            "error": "Your gallery storage limit has been reached.",
            "code": "quota_exceeded",
        }).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr(portal_account, "urlopen", fake_urlopen_quota)
    with pytest.raises(ts.TrainingQuotaExceededError):
        client.ingest_metrics("run-1", {"batchSeq": 1, "scalars": {"train/loss_total": {"steps": [1], "wallMs": [10], "values": [0.1]}}})


def test_client_ingest_uses_gzip_and_gt_dedup_skips_put(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(req, timeout=None, **kwargs):
        calls.append((req.get_method(), req.full_url, dict(req.header_items()), req.data))
        if req.full_url.endswith("/metrics"):
            assert req.get_header("Content-encoding") == "gzip"
            inflated = json.loads(gzip.decompress(req.data).decode("utf-8"))
            assert inflated["batchSeq"] == 1
            return _FakeHTTPResponse(200, b'{"ok":true,"ackedSeq":1}')
        if req.full_url.endswith("/gt/presign"):
            return _FakeHTTPResponse(
                200,
                json.dumps({
                    "deduplicated": True,
                    "alreadyUploaded": True,
                    "asset": {"id": "gt-existing-1", "cameraName": "cam01", "ready": True},
                }).encode("utf-8"),
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(portal_account, "urlopen", fake_urlopen)
    client = ts.PortalTrainingClient(token="lfg_token", base_url="http://127.0.0.1:8000")
    res = client.ingest_metrics("run-1", {"batchSeq": 1, "scalars": {"train/loss_total": {"steps": [10], "wallMs": [100], "values": [0.2]}}})
    assert res == {"ok": True, "ackedSeq": 1}

    img = tmp_path / "cam01.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    gt = client.upload_gt("tr-1", "cam01", img)
    assert gt["id"] == "gt-existing-1"
    # Only presign was called — no PUT or complete!
    assert len(calls) == 2


def test_wal_worker_offline_catchup_and_quota_isolation(tmp_path):
    wal = tmp_path / "telemetry.wal"
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "runName": "mrnf-fast", "trainingTitle": "Garden", "hparams": {"strategy": "mrnf"}}),
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss_total": 0.2}}),
            json.dumps({"type": "scalars", "step": 20, "wallMs": 200, "values": {"train/loss_total": 0.15}}),
        ]) + "\n",
        encoding="utf-8",
    )

    class _FlakyClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def __init__(self):
            self.fail_ingest = True
            self.ingested = []
            self.finished = []

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-1", title=title, url="http://127.0.0.1:8000/training/tr-1/")

        def create_run(self, training_id, name, **kwargs):
            return {"id": "run-1", "lastIngestedSeq": 0}

        def ingest_metrics(self, run_id, payload):
            if self.fail_ingest:
                raise OSError("temporary network outage")
            self.ingested.append(payload)
            return {"ok": True, "ackedSeq": payload["batchSeq"]}

        def finish_run(self, run_id, status="completed"):
            self.finished.append((run_id, status))
            return {"id": run_id, "status": status}

    client = _FlakyClient()
    journal = ts.TrainingSyncJournal(tmp_path / "journal.json")
    worker = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Garden",
        run_name="mrnf-fast",
        run_uuid=str(uuid.uuid4()),
        flush_interval_sec=0.2,
    )

    # Tick 1: network down -> queued cleanly without raising into caller
    with pytest.raises(OSError):
        worker._tick()
    assert worker.status().queued_batches == 1

    # Tick 2: network restored + finish record appended -> drains backlog + finishes cleanly
    client.fail_ingest = False
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"type": "scalars", "step": 30, "wallMs": 300, "values": {"train/loss_total": 0.1}}) + "\n")
        fp.write(json.dumps({"type": "finish", "step": 30, "wallMs": 300, "status": "completed"}) + "\n")

    assert worker._tick() is True
    assert len(client.ingested) == 2
    assert [b["batchSeq"] for b in client.ingested] == [1, 2]
    assert client.finished == [("run-1", "completed")]
    assert worker.status().state == "finished"
    assert worker.status().last_synced_step == 30


@pytest.fixture
def panel_module(monkeypatch, tmp_path):
    from importlib import import_module
    from types import ModuleType
    import sys

    panel_space = SimpleNamespace(
        SIDE_PANEL="SIDE_PANEL",
        MAIN_PANEL_TAB="MAIN_PANEL_TAB",
        FLOATING="FLOATING",
        VIEWPORT_OVERLAY="VIEWPORT_OVERLAY",
        SCENE_HEADER="SCENE_HEADER",
        STATUS_BAR="STATUS_BAR",
    )
    panel_height_mode = SimpleNamespace(FILL="fill", CONTENT="content")
    panel_option = SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED", HIDE_HEADER="HIDE_HEADER")
    lf_stub = ModuleType("lichtfeld")
    lf_stub.ui = SimpleNamespace(
        PanelSpace=panel_space,
        PanelHeightMode=panel_height_mode,
        PanelOption=panel_option,
        tr=lambda key: key,
        property_group_info=lambda _group: {"properties": []},
        confirm_dialog=lambda *args, **kwargs: None,
    )
    lf_stub.optimization_params = lambda: None
    lf_stub.dataset_params = lambda: None
    lf_stub.get_scene = lambda: None
    lf_stub.start_training = lambda: None
    lf_stub._can_open_capture_frame_as_dataset = lambda: False
    lf_stub.training_start_overwrite_conflict = lambda: None
    lf_stub.loss_buffer = lambda: []
    lf_stub.trainer_densification_vram = lambda: None
    lf_stub.push_loss_to_element = lambda _el, _data: (0.0, 0.0)
    lf_stub.get_render_settings = lambda: None
    lf_stub.detect_dataset_info = lambda _path: None
    lf_stub.log = SimpleNamespace(error=lambda *_a, **_k: None, info=lambda *_a, **_k: None)
    lf_stub.io = SimpleNamespace(save_point_cloud_ply=lambda *_a, **_k: None)
    lf_stub.scene = SimpleNamespace(NodeType=SimpleNamespace(POINTCLOUD="POINTCLOUD"))
    lf_stub.get_telemetry_state = lambda: {
        "active": True,
        "wal_path": str(tmp_path / "telemetry.wal"),
        "run_uuid": "run-local-1",
        "origin_project_uuid": "44444444-4444-4444-8444-444444444444",
        "dataset_fingerprint": "fp-bonsai",
        "training_title": "Bonsai",
        "run_name": "mrnf-fast-30k",
    }
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    monkeypatch.delitem(sys.modules, "lfs_plugins.training_panel", raising=False)
    tp = import_module("lfs_plugins.training_panel")

    yield tp, lf_stub
    sys.modules.pop("lfs_plugins.training_panel", None)


def test_training_panel_portal_destination_picker_gating_and_suggestions(panel_module, tmp_path):
    tp, _ = panel_module
    class _FakeClient(_TestClient):
        base_url = "http://127.0.0.1:8000"

        def __init__(self, avail, trainings=()):
            self._avail = avail
            self._trainings = list(trainings)
            self.has_credentials = avail.reason != "sign_in_required"

        def check_availability(self):
            return self._avail

        def list_trainings(self, **kwargs):
            return list(self._trainings)

    # 1. Non-paying user -> hidden completely
    ctrl_nonpaid = ts.TrainingSyncController(
        journal=ts.TrainingSyncJournal(tmp_path / "j1.json"),
        client_factory=lambda: _FakeClient(ts.TrainingAvailability(available=False, reason="paid_required")),
    )
    snap_nonpaid = ctrl_nonpaid.refresh_sync()
    assert snap_nonpaid.signed_in is True
    assert snap_nonpaid.available is False

    # 2. Paying user -> available, capture-matched training auto-suggested at top!
    matched_training = ts.PortalTrainingSummary(
        id="tr-bonsai",
        title="Bonsai",
        run_count=3,
        best_psnr=30.4,
        matched_capture=True,
        url="http://127.0.0.1:8000/training/tr-bonsai/",
    )
    other_training = ts.PortalTrainingSummary(
        id="tr-garden",
        title="Garden",
        run_count=2,
        best_psnr=27.1,
        matched_capture=False,
        url="http://127.0.0.1:8000/training/tr-garden/",
    )
    quota = ts.QuotaInfo(quota_bytes=300 * 1024 * 1024, used_bytes=260 * 1024 * 1024, free_bytes=40 * 1024 * 1024)
    ctrl_paid = ts.TrainingSyncController(
        journal=ts.TrainingSyncJournal(tmp_path / "j2.json"),
        client_factory=lambda: _FakeClient(
            ts.TrainingAvailability(available=True, quota=quota),
            trainings=[matched_training, other_training],
        ),
    )
    snap_paid = ctrl_paid.refresh_sync(origin_project_uuid="44444444-4444-4444-8444-444444444444", dataset_fingerprint="fp-bonsai")
    assert snap_paid.available is True
    assert snap_paid.destination_mode == "existing"
    assert snap_paid.selected_training_id == "tr-bonsai"

    panel = tp.TrainingPanel()
    panel._portal_controller = ctrl_paid
    records = panel._portal_destination_records(snap_paid)
    assert records[0]["value"] == "__new__"
    assert records[1]["value"] == "tr-bonsai"
    assert "Matches this capture: Bonsai" in records[1]["label"]
    assert records[2]["value"] == "tr-garden"

    # Search filter narrows options while keeping "+ New Training" at top
    panel._portal_search_query = "gard"
    filtered = panel._portal_destination_records(snap_paid)
    assert [r["value"] for r in filtered] == ["__new__", "tr-garden"]


def test_wal_worker_handles_empty_truncated_and_corrupt_lines_and_midflight_backfill(tmp_path):
    wal = tmp_path / "telemetry.wal"
    # Empty WAL first
    wal.write_text("", encoding="utf-8")

    class _RecordingClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def __init__(self):
            self.ingested = []
            self.finished = []

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-bf", title=title, url="http://127.0.0.1:8000/training/tr-bf/")

        def create_run(self, training_id, name, **kwargs):
            return {"id": "run-bf", "lastIngestedSeq": 0}

        def ingest_metrics(self, run_id, payload):
            self.ingested.append(payload)
            return {"ok": True, "ackedSeq": payload["batchSeq"]}

        def finish_run(self, run_id, status="completed"):
            self.finished.append((run_id, status))
            return {"id": run_id, "status": status}

    client = _RecordingClient()
    journal = ts.TrainingSyncJournal(tmp_path / "journal.json")
    worker = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Midflight",
        run_name="run-1",
        run_uuid=str(uuid.uuid4()),
    )

    # Empty WAL tick does not fail or create empty batches
    assert worker._tick() is False
    assert client.ingested == []

    # Simulate pre-existing WAL written before mid-flight attach, including one corrupt line and one partial line without trailing '\n'
    partial = json.dumps({"type": "scalars", "step": 30, "wallMs": 300, "values": {"train/loss_total": 0.11}})
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "runName": "run-1", "trainingTitle": "Midflight", "hparams": {"strategy": "mrnf"}}),
            "{not valid json!!!",
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss_total": 0.25, "nan_val": float("nan")}}),
            json.dumps({"type": "scalars", "step": 20, "wallMs": 200, "values": {"train/loss_total": 0.18}}),
        ]) + "\n" + partial[:25],
        encoding="utf-8",
    )

    assert worker._tick() is True
    assert len(client.ingested) == 1
    batch1 = client.ingested[0]
    assert batch1["scalars"]["train/loss_total"]["steps"] == [10, 20]
    assert "nan_val" not in batch1["scalars"]

    # Complete the partial line + finish record -> offset resumes seamlessly and ingests step 30
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(partial[25:] + "\n")
        fp.write(json.dumps({"type": "finish", "step": 30, "wallMs": 300, "status": "completed"}) + "\n")

    assert worker._tick() is True
    assert len(client.ingested) == 2
    assert client.ingested[1]["scalars"]["train/loss_total"]["steps"] == [30]
    assert client.finished == [("run-bf", "completed")]


def test_wal_worker_quota_exceeded_pauses_cleanly_without_crashing(tmp_path):
    wal = tmp_path / "telemetry.wal"
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "runName": "run-q", "trainingTitle": "QuotaStudy", "hparams": {}}),
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss_total": 0.2}}),
        ]) + "\n",
        encoding="utf-8",
    )

    class _QuotaClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-q", title=title, url="http://127.0.0.1:8000/training/tr-q/")

        def create_run(self, training_id, name, **kwargs):
            return {"id": "run-q", "lastIngestedSeq": 0}

        def ingest_metrics(self, run_id, payload):
            raise ts.TrainingQuotaExceededError("Your gallery storage limit has been reached.")

    journal = ts.TrainingSyncJournal(tmp_path / "journal.json")
    worker = ts.TrainingWalSyncWorker(
        client=_QuotaClient(),
        journal=journal,
        wal_path=wal,
        training_title="QuotaStudy",
        run_name="run-q",
        run_uuid=str(uuid.uuid4()),
    )

    with pytest.raises(ts.TrainingQuotaExceededError):
        worker._tick()

    # Running through background loop catches quota_exceeded and sets clean worker status
    worker.start()
    worker.stop(timeout=2.0)
    st = worker.status()
    assert st.state == "quota_exceeded"


def test_journal_survives_corrupt_file_and_persists_across_restarts(tmp_path):
    jpath = tmp_path / "journal.json"
    jpath.write_text("{corrupt json", encoding="utf-8")
    j1 = ts.TrainingSyncJournal(jpath)
    assert j1.find_by_run_uuid("missing", portal_origin="http://127.0.0.1:8000") is None

    entry = ts.JournalRunEntry(
        portal_origin="http://127.0.0.1:8000",
        portal_training_id="tr-p",
        portal_training_title="Persist",
        portal_training_url="http://127.0.0.1:8000/training/tr-p/",
        portal_run_id="run-p",
        run_uuid="uuid-p",
        origin_project_uuid="proj-p",
        dataset_fingerprint="fp-p",
        last_acked_seq=3,
        last_step=500,
        hparams_hash="h1",
    )
    j1.upsert(entry)

    # Fresh instance reads persisted entry
    j2 = ts.TrainingSyncJournal(jpath)
    loaded = j2.find_by_project_uuid("proj-p", portal_origin="http://127.0.0.1:8000")
    assert loaded is not None
    assert loaded.portal_run_id == "run-p"
    assert loaded.last_step == 500


def test_cli_sync_run_auto_zips_headless_output_directory(monkeypatch, tmp_path):
    import zipfile

    run_dir = tmp_path / "headless_out"
    run_dir.mkdir()
    (run_dir / "metrics.csv").write_text("iteration,psnr,ssim,lpips,num_gaussians\n100,26.5,0.88,0.12,50000\n", encoding="utf-8")
    (run_dir / "training_config.json").write_text(json.dumps({"strategy": "mrnf", "iterations": 100}), encoding="utf-8")

    # 1. Verify _zip_headless_run_folder produces a valid archive with expected files
    zip_bytes = ts._zip_headless_run_folder(run_dir)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "metrics.csv" in names
        assert "training_config.json" in names

    # 2. Verify cli_sync_run routes through PortalTrainingClient.import_run
    captured = {}

    class _ImportClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def check_availability(self):
            return ts.TrainingAvailability(available=True)

        def list_trainings(self, *, query=""):
            return []

        def import_run(self, source_path, *, training_id="", training_title="", run_name="", fmt="auto"):
            captured["training_id"] = training_id
            captured["training_title"] = training_title
            captured["source_path"] = Path(source_path)
            captured["fmt"] = fmt
            captured["run_name"] = run_name
            return {
                "training": {"id": "tr-dir", "url": "http://127.0.0.1:8000/training/tr-dir/"},
                "run": {"id": "run-dir", "name": run_name or "headless_out"},
            }

    monkeypatch.setattr(ts, "PortalTrainingClient", _ImportClient)
    rc = ts.cli_sync_run(path=str(run_dir), training="DirStudy", run_name="run-from-dir", fmt="auto")
    assert rc == 0
    assert captured["training_title"] == "DirStudy"
    assert captured["source_path"] == run_dir
    assert captured["run_name"] == "run-from-dir"


def test_cli_sync_run_error_paths_write_stderr_without_nameerror(monkeypatch, capsys, tmp_path):
    class _UnpaidClient(_TestClient):
        def check_availability(self):
            return ts.TrainingAvailability(available=False, reason="paid_required", message="Paid account required.")

    monkeypatch.setattr(ts, "PortalTrainingClient", _UnpaidClient)
    rc = ts.cli_sync_run(path=str(tmp_path / "missing.wal"))
    assert rc == 1
    assert "Paid account required." in capsys.readouterr().err

    class _BoomClient(_TestClient):
        def check_availability(self):
            return ts.TrainingAvailability(available=True)

        def list_trainings(self, *, query=""):
            return []

        def import_run(self, *args, **kwargs):
            raise FileNotFoundError("Import source does not exist")

    monkeypatch.setattr(ts, "PortalTrainingClient", _BoomClient)
    rc2 = ts.cli_sync_run(path=str(tmp_path / "missing.wal"))
    assert rc2 == 1
    assert "Import source does not exist" in capsys.readouterr().err


def test_explicit_new_training_and_title_lookup_and_refresh_respect_user_choice(tmp_path):
    wal = tmp_path / "telemetry.wal"
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "originProjectUuid": "44444444-4444-4444-8444-444444444444", "datasetFingerprint": "fp-1", "hparams": {"strategy": "mrnf"}}),
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss_total": 0.1}}),
        ]) + "\n",
        encoding="utf-8",
    )

    calls = []

    class _Client(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def check_availability(self):
            return ts.TrainingAvailability(available=True)

        def list_trainings(self, **kwargs):
            return [
                ts.PortalTrainingSummary(id="tr-old", title="Bonsai", matched_capture=True, url="http://127.0.0.1:8000/training/tr-old/"),
                ts.PortalTrainingSummary(id="tr-named", title="Existing Ablation", matched_capture=False, url="http://127.0.0.1:8000/training/tr-named/"),
            ]

        def create_training(self, title, **kwargs):
            calls.append(("create_training", title, kwargs))
            return ts.PortalTrainingSummary(id="tr-new", title=title, url="http://127.0.0.1:8000/training/tr-new/")

        def create_run(self, training_id, name, **kwargs):
            calls.append(("create_run", training_id, name))
            return {"id": "run-new", "lastIngestedSeq": 0}

        def ingest_metrics(self, run_id, payload):
            return {"ok": True, "ackedSeq": payload["batchSeq"]}

        def finish_run(self, run_id, status="completed"):
            return {"id": run_id, "status": status}

    client = _Client()
    journal = ts.TrainingSyncJournal(tmp_path / "j.json")

    # 1. Explicit "+ New Training" passes get_or_create=False and does not hijack tr-old
    w_new = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Bonsai Ablation v2",
        run_name="ablation",
        run_uuid=str(uuid.uuid4()),
        origin_project_uuid="44444444-4444-4444-8444-444444444444",
        dataset_fingerprint="fp-1",
        create_new_training=True,
    )
    w_new._tick()
    assert calls[0][0] == "create_training"
    assert calls[0][1] == "Bonsai Ablation v2"
    assert calls[0][2]["get_or_create"] is False
    assert calls[1] == ("create_run", "tr-new", "ablation")

    # 2. Explicit --portal-training "Existing Ablation" finds existing training by exact title
    calls.clear()
    w_named = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Existing Ablation",
        run_name="named-run",
        run_uuid=str(uuid.uuid4()),
        explicit_training_title=True,
    )
    w_named._tick()
    assert calls == [("create_run", "tr-named", "named-run")]

    # 3. Refresh in TrainingSyncController does not overwrite explicit "+ New Training" choice
    ctrl = ts.TrainingSyncController(journal=journal, client_factory=lambda: client)
    snap1 = ctrl.refresh_sync(origin_project_uuid="44444444-4444-4444-8444-444444444444")
    assert snap1.destination_mode == "existing"
    assert snap1.selected_training_id == "tr-old"
    ctrl.set_destination("new", "")
    snap2 = ctrl.refresh_sync(origin_project_uuid="44444444-4444-4444-8444-444444444444")
    assert snap2.destination_mode == "new"
    assert snap2.selected_training_id == ""


def test_worker_midrun_hparams_patch_offline_finish_and_deleted_resume_fallback(tmp_path):
    wal = tmp_path / "telemetry.wal"
    run_uuid = str(uuid.uuid4())
    proj_uuid = str(uuid.uuid4())
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "hparams": {"strategy": "mrnf"}}),
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss_total": 0.2}}),
        ]) + "\n",
        encoding="utf-8",
    )

    class _Client(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def __init__(self):
            self.patched = []
            self.ingested = []
            self.finished = []
            self.fail_next_ingest = False

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-1", title=title, url="http://127.0.0.1:8000/training/tr-1/")

        def create_run(self, training_id, name, **kwargs):
            return {"id": "run-1", "lastIngestedSeq": 0}

        def get_training(self, training_id):
            return {"runs": [] if training_id == "tr-old" else [{"id": "run-1", "hparams": {"strategy": "mrnf"}}]}

        def update_run(self, run_id, **kwargs):
            self.patched.append((run_id, kwargs))
            return {"id": run_id}

        def ingest_metrics(self, run_id, payload):
            if self.fail_next_ingest:
                self.fail_next_ingest = False
                raise OSError("transient drop")
            self.ingested.append(payload)
            return {"ok": True, "ackedSeq": payload["batchSeq"]}

        def finish_run(self, run_id, status="completed"):
            self.finished.append((run_id, status))
            return {"id": run_id, "status": status}

    client = _Client()
    journal = ts.TrainingSyncJournal(tmp_path / "j.json")
    # Pre-seed stale journal entry pointing to a deleted Portal run -> run missing in training detail -> falls back to create_run!
    journal.upsert(ts.JournalRunEntry(
        portal_origin=client.base_url,
        portal_training_id="tr-old",
        portal_training_title="Old",
        portal_training_url="http://127.0.0.1:8000/training/tr-old/",
        portal_run_id="run-deleted",
        run_uuid="other-uuid",
        origin_project_uuid=proj_uuid,
        last_acked_seq=5,
        last_step=5,
        hparams_hash=ts.hparams_digest({"strategy": "mrnf"}),
    ))

    worker = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Study",
        run_name="run-1",
        run_uuid=run_uuid,
        origin_project_uuid=proj_uuid,
        explicit_training_title=False,
        resume_mode="continue",
    )
    worker._tick()
    assert worker.status().portal_run_id == "run-1"
    assert len(client.ingested) == 1

    # Append mid-run lf.log_hparams patch + scalar + failed finish while network drops on ingest
    client.fail_next_ingest = True
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"type": "meta", "hparams": {"late_param": 123}}) + "\n")
        fp.write(json.dumps({"type": "scalars", "step": 20, "wallMs": 200, "values": {"train/loss_total": 0.1}}) + "\n")
        fp.write(json.dumps({"type": "finish", "step": 20, "wallMs": 200, "status": "failed"}) + "\n")

    with pytest.raises(OSError):
        worker._tick()
    assert len(client.patched) == 1
    assert client.patched[0][1]["hparams"]["late_param"] == 123
    assert client.finished == []

    # Network returns: pending batch drains AND preserved "failed" finish status is delivered!
    worker._tick()
    assert len(client.ingested) == 2
    assert client.finished == [("run-1", "failed")]

    # Re-attaching a new worker to the same run_uuid + wal_path restores wal_offset without duplicating batches
    worker2 = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        run_uuid=run_uuid,
    )
    worker2._tick()
    assert len(client.ingested) == 2


def test_controller_account_signout_clears_state_and_notifies_subscribers(tmp_path):
    events = []

    class _PaidClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def check_availability(self):
            return ts.TrainingAvailability(available=True, quota=ts.QuotaInfo(quota_bytes=1000, used_bytes=100))

        def list_trainings(self, **kwargs):
            return [ts.PortalTrainingSummary(id="tr-1", title="Study 1")]

    ctrl = ts.TrainingSyncController(
        journal=ts.TrainingSyncJournal(tmp_path / "j.json"),
        client_factory=lambda: _PaidClient(),
    )
    unsub = ctrl.subscribe(lambda s: events.append((s.signed_in, s.available, len(s.trainings))))
    ctrl.refresh_sync()
    assert ctrl.snapshot().available is True
    assert len(ctrl.snapshot().trainings) == 1

    ctrl.handle_account_change(signed_in=False)
    snap = ctrl.snapshot()
    assert snap.signed_in is False
    assert snap.available is False
    assert snap.trainings == ()
    assert snap.quota is None
    assert events[-1] == (False, False, 0)
    unsub()


def test_training_panel_preinit_licht_project_uuid_and_path_stem_fallback(panel_module, tmp_path):
    tp, lf_stub = panel_module
    # Pre-init .licht state: trainer has NOT started so telemetry_state is empty,
    # while lf.project_uuid() and lf.project_path() identify the open .licht project.
    preinit_uuid = "55555555-5555-4555-8555-555555555555"
    lf_stub.get_telemetry_state = lambda: {}
    lf_stub.project_uuid = lambda: preinit_uuid
    lf_stub.project_path = lambda: "/captures/CathedralScan.licht"
    list_calls = []

    class _FakeClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def check_availability(self):
            return ts.TrainingAvailability(available=True)

        def list_trainings(self, *, origin_project_uuid="", dataset_fingerprint="", query="", archived="0"):
            list_calls.append((origin_project_uuid, dataset_fingerprint))
            matched = origin_project_uuid == preinit_uuid
            return [
                ts.PortalTrainingSummary(
                    id="tr-cathedral",
                    title="CathedralScan",
                    run_count=2,
                    best_psnr=31.2,
                    matched_capture=matched,
                    origin_project_uuid=preinit_uuid,
                    url="http://127.0.0.1:8000/training/tr-cathedral/",
                )
            ]

    ctrl = ts.TrainingSyncController(
        journal=ts.TrainingSyncJournal(tmp_path / "preinit_journal.json"),
        client_factory=lambda: _FakeClient(),
    )
    panel = tp.TrainingPanel()
    panel._portal_controller = ctrl

    assert panel._portal_origin_project_uuid() == preinit_uuid
    assert panel._portal_default_title() == "CathedralScan"

    # Pre-init context refresh queries with lf.project_uuid() and sets default title from .licht stem
    panel._refresh_portal_sync_context(force_fetch=False)
    if ctrl._refresh_thread is not None:
        ctrl._refresh_thread.join(timeout=5.0)
    snap = ctrl.snapshot()
    assert snap.new_training_title == "CathedralScan"
    assert snap.destination_mode == "existing"
    assert snap.selected_training_id == "tr-cathedral"
    assert list_calls == [(preinit_uuid, "")]

    # Transitioning to "running" with dataset_fingerprint arriving does NOT fire redundant API calls
    # or clobber the user's explicit destination choice!
    ctrl.set_destination("new", "")
    lf_stub.get_telemetry_state = lambda: {
        "active": True,
        "origin_project_uuid": preinit_uuid,
        "dataset_fingerprint": "fp-cathedral-abc",
    }
    panel._refresh_portal_sync_context(force_fetch=False, allow_refresh=False)
    assert len(list_calls) == 1
    assert ctrl.snapshot().destination_mode == "new"


def test_o1_idle_wal_tailing_and_gt_dedup(tmp_path, monkeypatch):
    # Verify O(1) idle WAL tailing skips Path.open() when file size is unchanged,
    # and GT upload caches identical camera files across multiple eval steps.
    wal = tmp_path / "o1.wal"
    gt_file = tmp_path / "cam0.png"
    gt_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "runName": "o1-run", "trainingTitle": "O1"}),
            json.dumps({"type": "media", "kind": "gt", "step": 100, "cameraName": "cam0", "path": str(gt_file)}),
        ]) + "\n",
        encoding="utf-8",
    )

    gt_uploads = []

    class _CountingClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-o1", title=title, url="http://127.0.0.1:8000/training/tr-o1/")

        def create_run(self, training_id, name, **kwargs):
            return {"id": "run-o1", "lastIngestedSeq": 0}

        def upload_gt(self, training_id, cam, path, *, prepared):
            assert prepared[0] == gt_file.read_bytes()
            gt_uploads.append((cam, str(path)))
            return {"id": "gt-1"}

    worker = ts.TrainingWalSyncWorker(
        client=_CountingClient(),
        journal=ts.TrainingSyncJournal(tmp_path / "o1_journal.json"),
        wal_path=wal,
        training_title="O1",
        run_name="o1-run",
        run_uuid=str(uuid.uuid4()),
    )
    assert worker._tick() is True
    assert len(gt_uploads) == 1

    # Idle tick must NOT open the WAL file at all (O(1) stat short-circuit)
    orig_open = Path.open
    open_calls = []

    def tracking_open(self, *args, **kwargs):
        if self == wal:
            open_calls.append(self)
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracking_open)
    assert worker._tick() is False
    assert open_calls == []
    monkeypatch.setattr(Path, "open", orig_open)

    # Second eval emitting identical GT bytes under another path/step (even with a newer mtime!) skips upload_gt!
    gt_copy = tmp_path / "cam0_step200.png"
    gt_copy.write_bytes(gt_file.read_bytes())
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"type": "media", "kind": "gt", "step": 200, "cameraName": "cam0", "path": str(gt_copy)}) + "\n")
    worker._tick()
    assert len(gt_uploads) == 1

    # Trailing incomplete JSON line within MAX_WAL_READ_BYTES must NOT set _wal_has_more=True (avoids spin)
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"type": "scalars", "step": 300, "wallMs": 3000, "values": {"train/loss": 0.1}}) + "\n")
        fp.write('{"type":"scalars","step":301')  # partial, no newline yet
    assert worker._tick()
    assert not worker._tick()
    assert worker.status().last_synced_step == 300


def test_worker_crash_recovery_preserves_unacked_batches_and_project_to_folder_switch(tmp_path):
    wal = tmp_path / "crash_recovery.wal"
    journal = ts.TrainingSyncJournal(tmp_path / "crash_journal.json")
    run_uuid = str(uuid.uuid4())
    wal.write_text(
        "\n".join([
            json.dumps({"type": "meta", "hparams": {"lr": 0.01}}),
            json.dumps({"type": "scalars", "step": 10, "wallMs": 100, "values": {"train/loss": 0.5}}),
        ]) + "\n",
        encoding="utf-8",
    )

    class _FlakyClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def __init__(self):
            self.ingested = []
            self.fail_next_ingest = False

        def create_training(self, title, **kwargs):
            return ts.PortalTrainingSummary(id="tr-cr", title=title, url="http://127.0.0.1:8000/training/tr-cr/")

        def create_run(self, tid, name, **kwargs):
            return {"id": "run-cr", "lastIngestedSeq": 0}

        def get_training(self, training_id):
            return {"runs": [{"id": "run-cr", "hparams": {"lr": 0.01}}]}

        def update_run(self, rid, **kwargs):
            return {}

        def ingest_metrics(self, rid, batch):
            if self.fail_next_ingest:
                self.fail_next_ingest = False
                raise OSError("transient disconnect")
            self.ingested.append(batch)
            return {"ok": True, "ackedSeq": batch["batchSeq"]}

    client = _FlakyClient()
    w1 = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Crash Test",
        run_name="r1",
        run_uuid=run_uuid,
    )
    assert w1._tick() is True
    assert len(client.ingested) == 1

    # Append meta patch + scalar batch in one tick while ingest fails -> simulate crash & fresh worker restart!
    client.fail_next_ingest = True
    with wal.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"type": "meta", "hparams": {"lr": 0.005}}) + "\n")
        fp.write(json.dumps({"type": "scalars", "step": 20, "wallMs": 200, "values": {"train/loss": 0.25}}) + "\n")
    with pytest.raises(OSError):
        w1._tick()

    entry_after_fail = journal.find_by_run_uuid(run_uuid)
    assert entry_after_fail is not None
    assert entry_after_fail.last_acked_seq == 1
    assert entry_after_fail.wal_offset < wal.stat().st_size

    # Fresh worker after restart must recover and deliver step 20!
    w2 = ts.TrainingWalSyncWorker(
        client=client,
        journal=journal,
        wal_path=wal,
        training_title="Crash Test",
        run_name="r1",
        run_uuid=run_uuid,
    )
    assert w2._tick() is True
    assert len(client.ingested) == 2
    assert client.ingested[1]["batchSeq"] == 2
    assert client.ingested[1]["scalars"]["train/loss"]["steps"] == [20]

    # Switching from a .licht project to a plain folder dataset updates unedited title & resets destination
    class _SwitchClient(_TestClient):
        base_url = "http://127.0.0.1:8000"
        has_credentials = True

        def check_availability(self):
            return ts.TrainingAvailability(available=True)

        def list_trainings(self, **_kw):
            return []

    ctrl = ts.TrainingSyncController(
        journal=ts.TrainingSyncJournal(tmp_path / "switch_journal.json"),
        client_factory=lambda: _SwitchClient(),
    )
    ctrl.update_capture_context(
        origin_project_uuid="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        default_title="CathedralScan",
        allow_refresh=False,
    )
    assert ctrl.snapshot().new_training_title == "CathedralScan"
    ctrl.set_destination("existing", "tr-cathedral")
    # Now user closes .licht and opens a raw folder dataset (origin_project_uuid == "")
    ctrl.update_capture_context(
        origin_project_uuid="",
        default_title="bonsai_folder",
        allow_refresh=False,
    )
    assert ctrl.snapshot().new_training_title == "bonsai_folder"
    assert ctrl.snapshot().selected_training_id == ""
    assert ctrl.snapshot().destination_mode == "new"




def _write(wal, *records):
    with wal.open("ab") as fp:
        for record in records:
            fp.write(json.dumps(record).encode() + b"\n")


def _scalar(step, **extra):
    return dict(type="scalar", step=step, tag="loss", value=0.1, **extra)


@pytest.fixture
def sync(tmp_path):
    wal = tmp_path / "shared.wal"
    journal = ts.TrainingSyncJournal(tmp_path / "journal.json")
    client = _TestClient()
    client.create_training = Mock(return_value=ts.PortalTrainingSummary("training", "Study"))
    client.create_run = Mock(return_value={"id": "remote", "lastIngestedSeq": 0})
    client.ingest_metrics = Mock(wraps=client.ingest_metrics)
    client.finish_run = Mock(return_value={"id": "remote", "status": "completed"})
    run_uuid = str(uuid.uuid4())

    def worker(**kwargs):
        return ts.TrainingWalSyncWorker(client=client, journal=journal, wal_path=wal, run_uuid=run_uuid, **kwargs)

    return SimpleNamespace(wal=wal, journal=journal, client=client, worker=worker, uuid=run_uuid,
                           saved=lambda: journal.find_by_run_uuid(run_uuid))


def test_shared_wal_filters_foreign_sections_points_metadata_media_and_finish(sync, monkeypatch):
    monkeypatch.setattr(ts, "MAX_WAL_READ_BYTES", 80)
    _write(sync.wal, dict(type="meta", runUuid="old", hparams={"wrong": True}),
           _scalar(100), dict(type="finish", status="failed"),
           dict(type="meta", runUuid=sync.uuid, hparams={"right": True}),
           _scalar(1), _scalar(200, runUuid="old"),
           dict(type="media", path="foreign.png", runUuid="old"),
           dict(type="finish", status="failed", runUuid="old"))
    sync.worker()._tick()
    assert sync.client.create_run.call_args.kwargs["hparams"] == {"right": True}
    assert sync.client.ingest_metrics.call_args.args[1]["scalars"]["loss"]["steps"] == [1]
    sync.client.finish_run.assert_not_called()
    _write(sync.wal, dict(type="meta", runUuid="old"), _scalar(500), dict(type="finish", status="failed"))
    sync.worker()._tick()
    sync.client.ingest_metrics.assert_called_once()
    sync.client.finish_run.assert_not_called()


@pytest.mark.parametrize("status", [400, 503])
def test_empty_http_error_never_accepted(monkeypatch, status):
    monkeypatch.setattr(portal_account, "urlopen", lambda *a, **kw: _FakeHTTPResponse(status, b""))
    client = ts.PortalTrainingClient(token="test", base_url="http://127.0.0.1")
    with pytest.raises(PortalHTTPError) as error:
        client.create_training("Study")
    assert error.value.status == status


@pytest.mark.parametrize("reply", [{}, {"ok": False, "ackedSeq": 1}, {"ok": True, "ackedSeq": 2},
                                   {"ok": True, "ackedSeq": True}, {"ok": True}])
def test_ack_must_match_before_cursor_commit(sync, reply):
    _write(sync.wal, _scalar(1), dict(type="finish", status="completed"))
    sync.client.ingest_metrics.side_effect = [reply]
    with pytest.raises(ts.PortalProtocolError, match="acknowledge"):
        sync.worker()._tick()
    entry = sync.saved()
    assert (entry.wal_offset, entry.last_acked_seq) == (0, 0)
    assert entry.inflight["payload"]["batchSeq"] == 1
    sync.client.finish_run.assert_not_called()


@pytest.mark.parametrize("one_line", [True, False])
def test_partial_ack_201_tags_restart_after_wal_grows(sync, one_line):
    values = {f"metric/{i}": i for i in range(201)}
    if one_line:
        _write(sync.wal, dict(type="scalars", step=1, values=values))
    else:
        _write(sync.wal, *(dict(type="scalar", step=1, tag=k, value=v) for k, v in values.items()))
    ingest = sync.client.ingest_metrics
    ingest.side_effect = [{"ok": True, "ackedSeq": 1}, ConnectionError()]
    with pytest.raises(ConnectionError):
        sync.worker()._tick()
    entry = sync.saved()
    assert entry.last_acked_seq == 1
    assert entry.scalar_index == (200 if one_line else 0)
    assert entry.wal_offset == (0 if one_line else sum(map(len, sync.wal.read_bytes().splitlines(True)[:200])))
    _write(sync.wal, _scalar(2))
    ingest.side_effect = None
    sync.worker()._tick()
    batches = [c.args[1] for c in ingest.call_args_list]
    assert [b["batchSeq"] for b in batches] == [1, 2, 2, 3]
    assert [len(b["scalars"]) for b in batches] == [200, 1, 1, 1]
    assert batches[1] == batches[2]
    assert set(batches[0]["scalars"]) | set(batches[1]["scalars"]) == set(values)
    assert sync.saved().wal_offset == sync.wal.stat().st_size


@pytest.mark.parametrize("opts, expected", [
    ({"create_new_training": True}, "training"), ({"training_id": "chosen"}, "chosen"),
    ({"training_title": "Named"}, "named")])
def test_explicit_choice_overrides_old_project_journal(sync, opts, expected):
    sync.journal.upsert(ts.JournalRunEntry(sync.client.base_url, "old", "Old", "", "parent", "previous", "project"))
    sync.client.list_trainings = Mock(return_value=[ts.PortalTrainingSummary("named", "Named")])
    _write(sync.wal, dict(type="meta", originProjectUuid="project"), _scalar(10))
    sync.worker(**opts)._tick()
    assert sync.client.create_run.call_args.args[0] == expected
    if opts.get("create_new_training"):
        assert not sync.client.create_training.call_args.kwargs["get_or_create"]


def test_fork_forwards_local_uuid_to_portal(sync, monkeypatch):
    sync.journal.upsert(ts.JournalRunEntry(sync.client.base_url, "old", "Old", "", "parent", "previous", "project"))
    bodies = []

    def request(req, **kwargs):
        if req.full_url.endswith("/fork"):
            bodies.append(json.loads(req.data))
            return _FakeHTTPResponse(201, b'{"id":"child"}')
        assert req.full_url.endswith("/child/metrics")
        return _FakeHTTPResponse(200, b'{"ok":true,"ackedSeq":1}')

    monkeypatch.setattr(portal_account, "urlopen", request)
    client = ts.PortalTrainingClient(token="test", base_url=sync.client.base_url)
    _write(sync.wal, _scalar(10))
    ts.TrainingWalSyncWorker(client=client, journal=sync.journal, wal_path=sync.wal, run_uuid=sync.uuid,
                             origin_project_uuid="project", resume_mode="fork")._tick()
    assert bodies[0]["clientRunUuid"] == sync.uuid
    assert bodies[0]["forkedAtStep"] == 10


@pytest.mark.parametrize("terminal", ["failed", "stopped", "completed"])
def test_restart_drains_media_before_original_finish(sync, terminal, tmp_path):
    image = tmp_path / "frame.png"
    _write(sync.wal, _scalar(1), dict(type="media", path=str(image)), dict(type="finish", status=terminal))
    with pytest.raises(FileNotFoundError):
        sync.worker()._tick()
    assert sync.saved().pending_finish == terminal
    assert len(sync.saved().pending_media) == 1
    sync.client.finish_run.assert_not_called()
    image.write_bytes(b"frame")
    sync.client.upload_media = Mock()
    sync.client.finish_run.side_effect = [ConnectionError(), {"status": terminal}]
    with pytest.raises(ConnectionError):
        sync.worker()._tick()
    assert not sync.saved().pending_media
    assert sync.saved().pending_finish == terminal
    worker = sync.worker()
    worker.finish("completed")
    worker._tick()
    assert [c.args[1] for c in sync.client.finish_run.call_args_list] == [terminal, terminal]
    sync.client.upload_media.assert_called_once()
    assert sync.saved().finished and not sync.saved().pending_finish


def test_media_retry_reuses_reservation_and_successful_put(tmp_path, monkeypatch):
    image = tmp_path / "test.png"
    image.write_bytes(b"frame")
    client = ts.PortalTrainingClient(token="test", base_url="http://127.0.0.1")
    reserve = {"asset": {"id": "asset"}, "uploadUrl": "http://127.0.0.1/upload"}
    request = Mock(side_effect=[reserve, ConnectionError(), {"id": "asset"}])
    put = Mock(side_effect=[ConnectionError(), None])
    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(client, "_put_presigned", put)
    kwargs = dict(kind="custom", step=1, camera_name="cam", tag="tag", image_path=image)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            client.upload_media("remote", **kwargs)
    assert client.upload_media("remote", **kwargs) == {"id": "asset"}
    assert [c.args[1] for c in request.call_args_list] == [
        "/runs/remote/media/presign", "/media/asset/complete", "/media/asset/complete"]
    assert put.call_count == 2


def test_reattach_patch_merges_remote_hparams(sync):
    _write(sync.wal, _scalar(1))
    sync.worker()._tick()
    _write(sync.wal, dict(type="meta", hparams={"late": 2}))
    sync.client.get_training = Mock(return_value={"runs": [{"id": "remote", "hparams": {"server": 1}}]})
    sync.client.update_run = Mock()
    sync.worker()._tick()
    sync.client.update_run.assert_called_once_with("remote", hparams={"server": 1, "late": 2})


@pytest.mark.parametrize("code", [400, 401, 403, 404, 409, 413, 422])
def test_permanent_ingest_error_stops_worker(sync, code):
    _write(sync.wal, _scalar(1))
    sync.client.ingest_metrics.side_effect = PortalHTTPError(code, "rejected")
    worker = sync.worker()
    worker.start()
    worker._thread.join(2)
    assert not worker._thread.is_alive()
    assert worker.status().state == "error"
    assert str(code) in worker.status().error_message
    sync.client.ingest_metrics.assert_called_once()
    assert sync.saved().wal_offset == 0


def test_ui_attach_detach_is_nonblocking_and_old_generation_cannot_publish(sync):
    entered, release, synced = threading.Event(), threading.Event(), threading.Event()
    _write(sync.wal, _scalar(1))

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return {"ok": True, "ackedSeq": 1}

    sync.client.ingest_metrics.side_effect = delayed
    ctrl = ts.TrainingSyncController(journal=sync.journal, client_factory=lambda: sync.client)
    ctrl.subscribe(lambda s: synced.set() if s.sync_status.state == "synced" else None)
    ctrl.attach(sync.wal, run_uuid=sync.uuid)
    assert entered.wait(2)
    old = ctrl._worker
    try:
        replacement = threading.Thread(target=ctrl.attach, args=(sync.wal,), kwargs={"run_uuid": sync.uuid})
        replacement.start()
        replacement.join(1)
        assert not replacement.is_alive()
        old._on_status(ts.TrainingSyncStatus(state="error"))
        assert ctrl.snapshot().sync_status.state == "connecting"
    finally:
        release.set()
    assert synced.wait(2)
    ctrl.detach()
    ctrl._tail.join(2)
    sync.client.finish_run.assert_not_called()
    assert not ctrl.snapshot().sync_enabled
    ctrl.attach(sync.wal, run_uuid=sync.uuid)
    ctrl.finish("failed")
    ctrl._tail.join(2)
    sync.client.finish_run.assert_called_once_with("remote", "failed")


def test_stale_refresh_cannot_reselect_previous_project(sync):
    entered, release = threading.Event(), threading.Event()

    def delayed(**kwargs):
        entered.set()
        assert release.wait(5)
        return [ts.PortalTrainingSummary("old", "Old", matched_capture=True)]

    sync.client.list_trainings = delayed
    ctrl = ts.TrainingSyncController(journal=sync.journal, client_factory=lambda: sync.client)
    ctrl.update_capture_context(origin_project_uuid="old")
    ctrl.set_destination("existing", "old")
    assert entered.wait(2)
    ctrl.update_capture_context(origin_project_uuid="new", allow_refresh=False)
    release.set()
    ctrl._refresh_thread.join(2)
    assert ctrl.snapshot().selected_training_id == ""
    assert not ctrl.snapshot().trainings


def test_headless_availability_is_async_and_timeout_is_reported(sync, tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def delayed():
        entered.set()
        assert release.wait(5)
        return ts.TrainingAvailability(True)

    _write(sync.wal, _scalar(1))
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ts, "_headless_worker", None)
    monkeypatch.setattr(ts, "PortalTrainingClient", lambda: sync.client)
    sync.client.check_availability = delayed
    try:
        assert ts.start_headless_sync(wal_path=sync.wal, run_uuid=sync.uuid)
        assert entered.wait(2)
        assert not ts.finish_headless_sync(final_status="failed", timeout=0.01)
    finally:
        release.set()
    assert ts.finish_headless_sync(timeout=2)
    sync.client.finish_run.assert_called_once_with("remote", "failed")


def test_validate_histograms_events_evals_and_advertised_limits(sync):
    _write(sync.wal, dict(type="event", step=1, metadata={"large": "x" * 16384}),
           dict(type="eval", step=1, perView=[{"camera": str(i)} for i in range(2001)]))
    sync.worker()._tick()
    payload = sync.client.ingest_metrics.call_args.args[1]
    assert len(json.dumps(payload["events"][0]["metadata"])) <= 16384
    assert len(payload["evals"][0]["perView"]) == 2000
    _write(sync.wal, dict(type="histogram", tag="count", step=1, bins=[1] * 65))
    with pytest.raises(ValueError, match="64 bins"):
        sync.worker()._tick()
    for limits in (dict(max_compressed_batch_bytes=10), dict(max_inflated_batch_bytes=10)):
        with pytest.raises(OverflowError):
            ts._compressed(payload, ts.QuotaInfo(**limits))


def test_zip_includes_ground_truth_and_refuses_oversized_archive(tmp_path):
    import zipfile

    gt = tmp_path / "telemetry_media" / "gt" / "cam.png"
    gt.parent.mkdir(parents=True)
    gt.write_bytes(b"frame")
    with zipfile.ZipFile(io.BytesIO(ts._zip_headless_run_folder(tmp_path))) as archive:
        assert archive.read("telemetry_media/gt/cam.png") == b"frame"
    with pytest.raises(ValueError, match="import limit"):
        ts._zip_headless_run_folder(tmp_path, max_bytes=16)


@pytest.mark.parametrize("status", [429, 503])
def test_transient_availability_catches_up_from_wal(sync, status):
    offline, online = threading.Event(), threading.Event()
    _write(sync.wal, _scalar(1))
    sync.client.check_availability = Mock(side_effect=[PortalHTTPError(status, "retry"), ts.TrainingAvailability(True)])

    def on_status(st):
        if st.state == "offline":
            offline.set()
        if st.state == "synced":
            online.set()

    worker = sync.worker(on_status=on_status)
    worker.start()
    assert offline.wait(2)
    assert online.wait(3)
    assert worker.stop(final_status="completed", timeout=2).state == "finished"
    assert sync.saved().last_acked_seq == 1


def test_matching_resume_segment_is_not_posted_again(sync):
    sync.journal.upsert(ts.JournalRunEntry(sync.client.base_url, "old", "Old", "", "parent", "previous", "project"))
    sync.client.get_training = Mock(return_value={"runs": [{
        "id": "parent", "lastIngestedSeq": 3, "resumeSegments": [{"note": f"Studio {sync.uuid}"}]}]})
    sync.client.resume_run = Mock()
    _write(sync.wal, _scalar(20))
    sync.worker(origin_project_uuid="project", resume_mode="continue")._tick()
    sync.client.resume_run.assert_not_called()
    assert sync.saved().portal_run_id == "parent"
    assert sync.saved().last_acked_seq == 4


def test_capture_context_never_waits_for_journal(sync, monkeypatch):
    entered, release, updated = threading.Event(), threading.Event(), threading.Event()

    def delayed(**kwargs):
        entered.set()
        assert release.wait(5)
        return "new", None

    monkeypatch.setattr(sync.journal, "recommend_resume_mode", delayed)
    ctrl = ts.TrainingSyncController(journal=sync.journal, client_factory=lambda: sync.client)

    def update():
        ctrl.update_capture_context(origin_project_uuid="project", resumed_at_step=20, allow_refresh=False)
        updated.set()

    thread = threading.Thread(target=update)
    thread.start()
    try:
        assert entered.wait(2)
        assert updated.wait(1)
    finally:
        release.set()
        thread.join(2)


def test_payload_limit_splits_without_losing_points(sync):
    _write(sync.wal, *(_scalar(i) for i in range(50)))
    sync.client.check_availability = Mock(return_value=ts.TrainingAvailability(
        True, quota=ts.QuotaInfo(max_compressed_batch_bytes=125, max_inflated_batch_bytes=265)))
    worker = sync.worker()
    worker.start()
    assert worker.stop(final_status="completed", timeout=2).state == "finished"
    batches = [c.args[1] for c in sync.client.ingest_metrics.call_args_list]
    assert len(batches) > 1
    for payload in batches:
        raw = ts._json(payload)
        assert len(raw) <= 265 and len(gzip.compress(raw, compresslevel=5)) <= 125
    assert [s for b in batches for s in b["scalars"]["loss"]["steps"]] == list(range(50))


def test_failed_shutdown_before_binding_recovers_terminal_status(sync):
    _write(sync.wal, _scalar(10))
    sync.journal.defer_finish(sync.uuid, "stopped")
    worker = sync.worker()
    worker.finish("completed")
    worker._tick()
    sync.client.finish_run.assert_called_once_with("remote", "stopped")
    assert sync.saved().finished
    assert not sync.journal.deferred_finish(sync.uuid)


def test_restart_after_media_put_only_retries_completion(sync, tmp_path, monkeypatch):
    image = tmp_path / "cam.png"
    image.write_bytes(b"frame")
    _write(sync.wal, _scalar(1))
    sync.worker()._tick()
    _write(sync.wal, dict(type="media", path=str(image)), dict(type="finish", status="stopped"))
    requests = []

    def request(req, **kwargs):
        requests.append(req.full_url.split("/")[-1])
        if requests[-1] == "presign":
            return _FakeHTTPResponse(201, b'{"asset":{"id":"asset"},"uploadUrl":"http://127.0.0.1/upload"}')
        if requests[-1] == "complete" and requests.count("complete") == 1:
            raise OSError("offline")
        if requests[-1] == "finish":
            assert json.loads(req.data)["status"] == "interrupted"
        return _FakeHTTPResponse(200, b'{"id":"asset"}')

    def worker():
        client = ts.PortalTrainingClient(token="test", base_url=sync.client.base_url)
        return ts.TrainingWalSyncWorker(client=client, journal=sync.journal, wal_path=sync.wal, run_uuid=sync.uuid)

    monkeypatch.setattr(portal_account, "urlopen", request)
    monkeypatch.setattr(ts, "urlopen", request)
    with pytest.raises(OSError):
        worker()._tick()
    assert sync.saved().uploaded_asset == "asset"
    assert "uploadUrl" not in sync.journal.path.read_text()
    worker()._tick()
    assert requests == ["presign", "upload", "complete", "complete", "finish"]


def test_reattach_with_explicit_new_training_creates_new_destination(sync):
    _write(sync.wal, _scalar(1))
    sync.worker()._tick()
    assert sync.client.create_training.call_count == 1
    assert sync.client.create_run.call_count == 1
    sync.client.create_training.return_value = ts.PortalTrainingSummary(
        "new-training", "Fresh Study", url="http://127.0.0.1/training/new-training/"
    )
    sync.client.create_run.return_value = {"id": "remote-2", "lastIngestedSeq": 0}
    reattached = sync.worker(create_new_training=True, training_title="Fresh Study")
    reattached._tick()
    assert sync.client.create_training.call_count == 2
    assert sync.client.create_run.call_count == 2
    assert reattached._entry.portal_training_id == "new-training"
    assert reattached._entry.portal_run_id == "remote-2"


def test_reattach_to_second_training_reuses_destination_cursor_without_duplicate_run(sync):
    _write(sync.wal, _scalar(1))
    sync.worker()._tick()
    assert sync.client.create_run.call_count == 1
    sync.client.create_run.return_value = {"id": "remote-b", "lastIngestedSeq": 0}
    w1 = sync.worker(training_id="training-b")
    w1._tick()
    assert sync.client.create_run.call_count == 2
    assert w1._entry.portal_training_id == "training-b"
    assert w1._entry.portal_run_id == "remote-b"

    _write(sync.wal, _scalar(2))
    w2 = sync.worker(training_id="training-b")
    w2._tick()
    # Second reattach to training-b restores B's journal entry instead of creating a duplicate run.
    assert sync.client.create_run.call_count == 2
    assert w2._entry.portal_run_id == "remote-b"
    assert w2._entry.last_step == 2


def test_permanently_missing_media_skips_fast_within_finish_deadline(sync, tmp_path):
    import time

    missing1 = tmp_path / "vanished1.png"
    missing2 = tmp_path / "vanished2.png"
    _write(
        sync.wal,
        _scalar(1),
        dict(type="media", kind="eval_render", step=1, cameraName="cam0", path=str(missing1)),
        dict(type="media", kind="eval_render", step=1, cameraName="cam1", path=str(missing2)),
        _scalar(2),
    )
    worker = sync.worker(flush_interval_sec=0.1)
    worker.start()
    t0 = time.monotonic()
    status = worker.stop(final_status="completed", timeout=3.0)
    elapsed = time.monotonic() - t0
    assert status.state == "finished"
    assert elapsed < 2.5
    sync.client.finish_run.assert_called_once_with("remote", "completed")
    assert sync.saved().last_step == 2
    assert "missing" in sync.saved().media_error.lower()


def test_project_switch_and_finish_reset_sync_enabled(tmp_path):
    client = _TestClient()
    ctrl = ts.TrainingSyncController(
        client_factory=lambda: client,
        journal=ts.TrainingSyncJournal(tmp_path / "journal.json"),
    )
    ctrl.update_capture_context(origin_project_uuid="proj-a", dataset_fingerprint="fp-a", allow_refresh=False)
    ctrl.set_sync_enabled(True)
    assert ctrl.snapshot().sync_enabled is True
    ctrl.update_capture_context(origin_project_uuid="proj-b", dataset_fingerprint="fp-b", allow_refresh=False)
    assert ctrl.snapshot().sync_enabled is False
    ctrl.set_sync_enabled(True)
    ctrl.finish("completed", timeout=0.5)
    assert ctrl.snapshot().sync_enabled is False

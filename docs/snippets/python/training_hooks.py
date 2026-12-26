"""Lifecycle-safe training hooks with lf.ControlSession, lf.context(), and lf.session()."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


class TrainingTelemetry:
    """Collect step and save events using a scoped ControlSession."""

    def __init__(self, log_path: Path, report_every: int = 500) -> None:
        self.log_path = log_path
        self.report_every = report_every
        self.events: list[dict[str, Any]] = []
        self._hooks: lf.ControlSession | None = lf.ControlSession()
        self._hooks.on_training_start(self._on_start)
        self._hooks.on_post_step(self._on_post_step)
        self._hooks.on_save_end(self._on_save_end)
        self._hooks.on_training_end(self._on_end)

    def _on_start(self, payload: dict[str, Any]) -> None:
        self.events.append({"event": "start", "iterations": int(payload.get("iterations", 0))})

    def _on_post_step(self, payload: dict[str, Any]) -> None:
        iteration = int(payload.get("iteration", 0))
        if iteration > 0 and iteration % self.report_every == 0:
            self.events.append(
                {
                    "event": "step",
                    "iteration": iteration,
                    "loss": float(payload.get("loss", 0.0)),
                    "num_splats": int(payload.get("num_splats", 0)),
                    "is_refining": bool(payload.get("is_refining", False)),
                }
            )

    def _on_save_end(self, payload: dict[str, Any]) -> None:
        self.events.append(
            {
                "event": "save_end",
                "snapshot_id": str(payload.get("snapshot_id", "")),
                "ok": bool(payload.get("ok", False)),
                "type": str(payload.get("type", "")),
            }
        )

    def _on_end(self, payload: dict[str, Any]) -> None:
        self.events.append(
            {
                "event": "end",
                "iteration": int(payload.get("iteration", 0)),
                "terminal_state": str(payload.get("terminal_state", "unknown")),
            }
        )
        self.log_path.write_text(json.dumps(self.events, indent=2) + "\n", encoding="utf-8")

    def close(self) -> None:
        """Unregister all callbacks owned by this ControlSession."""
        if self._hooks is not None:
            self._hooks.clear()
            self._hooks = None


def main() -> None:
    # Verify all v0.5.5 training hook enum points and session/context objects
    expected_hooks = {
        lf.Hook.training_start,
        lf.Hook.iteration_start,
        lf.Hook.pre_optimizer_step,
        lf.Hook.post_step,
        lf.Hook.training_end,
        lf.Hook.save_start,
        lf.Hook.save_end,
    }
    assert len(expected_hooks) == 7

    ctx = lf.context()
    ctx.refresh()
    gaussians = lf.gaussians()
    session = lf.session()
    assert ctx.iteration >= 0
    assert gaussians.count >= 0
    assert callable(session.pause) and callable(session.request_stop)

    with tempfile.TemporaryDirectory() as tmp_dir:
        telemetry_path = Path(tmp_dir) / "telemetry.json"
        telemetry = TrainingTelemetry(telemetry_path, report_every=100)

        # Exercise callback handlers with canonical v0.5.5 payload shapes
        telemetry._on_start({"iterations": 1000})
        telemetry._on_post_step(
            {"iteration": 100, "loss": 0.042, "num_splats": 12000, "is_refining": True}
        )
        telemetry._on_save_end({"snapshot_id": "snap-1", "ok": True, "type": "final"})
        telemetry._on_end({"iteration": 1000, "terminal_state": "completed"})
        telemetry.close()

        recorded = json.loads(telemetry_path.read_text(encoding="utf-8"))
        assert [row["event"] for row in recorded] == ["start", "step", "save_end", "end"]
        assert recorded[-1]["terminal_state"] == "completed"

    assert FIXTURES.is_dir()
    print(f"Training hooks OK: verified {len(expected_hooks)} hook points and ControlSession")


if __name__ == "__main__":
    main()

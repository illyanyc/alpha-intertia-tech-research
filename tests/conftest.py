import socket
import sys
from pathlib import Path

import pytest

from research.graph import nightly

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to open an outbound network connection."""
    real_connect = socket.socket.connect

    def guarded(self: socket.socket, address: object) -> None:
        if self.family == socket.AF_UNIX:
            return real_connect(self, address)
        raise RuntimeError(f"tests must not open network connections (tried {address!r})")

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture(autouse=True)
def _no_graph_units(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """On the droplet (deploy/update.sh runs the suite there) graph jobs must not start real systemd units."""
    monkeypatch.setattr(nightly, "UNIT_TEMPLATE", tmp_path / "no-such-unit@.service")

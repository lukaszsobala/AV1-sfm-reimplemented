"""Loading DISK's weights (av1sfm.learned.disk_weights)."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kornia")

from av1sfm import learned


@pytest.fixture(scope="module")
def weights():
    try:
        return learned.disk_weights()
    except RuntimeError as e:
        if "could not get" not in str(e):
            raise
        pytest.skip(f"weights not cached and no download: {e}")


def test_disk_runs_with_the_weights(weights):
    from kornia.feature import DISK

    disk = DISK().eval()
    disk.load_state_dict(weights)
    with torch.inference_mode():
        heatmap, descriptors = disk.heatmap_and_dense_descriptors(torch.zeros(1, 3, 32, 48))
    assert heatmap.shape == (1, 1, 32, 48)
    assert descriptors.shape == (1, 128, 32, 48)


class Malicious:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


def test_other_files_are_not_unpickled(tmp_path, monkeypatch):
    marker = tmp_path / "executed"
    path = tmp_path / "checkpoints" / learned.DISK_FILE
    path.parent.mkdir()
    path.write_bytes(pickle.dumps(Malicious(marker)))
    before = path.read_bytes()
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    def offline(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(torch.hub, "download_url_to_file", offline)
    with pytest.raises(RuntimeError, match="could not get DISK's weights"):
        learned.disk_weights()
    assert not marker.exists()
    assert path.read_bytes() == before

"""DISK + LightGlue (av1sfm.learned): matching, and loading DISK's weights."""

from __future__ import annotations

import hashlib
import pickle
import socket
from pathlib import Path

import numpy as np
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


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    """The weights' path in an empty hub cache."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    return tmp_path / "hub" / "checkpoints" / learned.DISK_FILE


def test_other_files_are_not_unpickled(tmp_path, monkeypatch, cache):
    """Neither a cached nor a downloaded file with another hash is loaded."""
    marker, served = tmp_path / "executed", tmp_path / "served.pth"
    bad = pickle.dumps(Malicious(marker))
    cache.parent.mkdir(parents=True)
    cache.write_bytes(bad)
    served.write_bytes(bad)
    monkeypatch.setattr(learned, "DISK_URLS", (served.as_uri(),))
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        learned.disk_weights()
    assert not marker.exists()
    assert cache.read_bytes() == bad


def test_stalled_server_falls_back_to_the_next_url(tmp_path, monkeypatch, cache):
    good = tmp_path / "good.pth"
    torch.save({"extractor": {"w": torch.arange(3)}}, good)
    with socket.create_server(("127.0.0.1", 0)) as stalled:  # accepts, never answers
        url = f"http://127.0.0.1:{stalled.getsockname()[1]}/{learned.DISK_FILE}"
        monkeypatch.setattr(learned, "DISK_URLS", (url, good.as_uri()))
        monkeypatch.setattr(learned, "DOWNLOAD_TIMEOUT", 0.2)
        monkeypatch.setattr(learned, "DISK_SHA256", hashlib.sha256(good.read_bytes()).hexdigest())
        weights = learned.disk_weights()
    assert torch.equal(weights["w"], torch.arange(3))
    assert [p.name for p in cache.parent.iterdir()] == [learned.DISK_FILE]  # no leftovers
    assert cache.read_bytes() == good.read_bytes()


@pytest.mark.parametrize("prune", [True, False])
@pytest.mark.parametrize("name", ["cpu", "xpu", "cuda"])
def test_an_image_matches_itself(weights, name, prune):
    """On an Intel GPU this needs the pruning threshold that kornia 0.9.2 lacks."""
    if name != "cpu" and not getattr(torch, name).is_available():
        pytest.skip(f"no {name} device")
    if not list((Path(torch.hub.get_dir()) / "checkpoints").glob("disk_lightglue*")):
        pytest.skip("LightGlue's weights are not cached")
    model = learned.DiskLightGlue(torch.device(name), max_keypoints=256, prune=prune)
    assert model.mixed_precision == (name != "cpu")
    keypoints = torch.rand(200, 2, generator=torch.Generator().manual_seed(0)) * 300
    descriptors = torch.randn(200, 128, generator=torch.Generator().manual_seed(1))
    descriptors = torch.nn.functional.normalize(descriptors, dim=-1)
    f = learned.Features(keypoints.to(name), descriptors.to(name), (320, 300))
    matches = model.match(f, f)
    assert matches.dtype == np.uint32
    assert len(matches) > 150
    assert (matches[:, 0] == matches[:, 1]).all()
    empty = learned.Features(f.keypoints[:0], f.descriptors[:0], f.size)
    assert model.match(f, empty).shape == (0, 2)


@pytest.mark.parametrize("name", ["xpu", "cuda"])
def test_pruned_points_keep_their_indices(weights, name):
    """More keypoints than the threshold, half of them without a counterpart."""
    if not getattr(torch, name).is_available():
        pytest.skip(f"no {name} device")
    if not list((Path(torch.hub.get_dir()) / "checkpoints").glob("disk_lightglue*")):
        pytest.skip("LightGlue's weights are not cached")
    model = learned.DiskLightGlue(torch.device(name))
    n = 2000
    assert n > model.lightglue.pruning_min_kpts(model.device)
    g = torch.Generator().manual_seed(0)
    keypoints = torch.rand(n, 2, generator=g) * 1000
    descriptors = torch.nn.functional.normalize(torch.randn(2, n, 128, generator=g), dim=-1)
    order = torch.randperm(n, generator=g)  # point i of image 1 is point order[i] of image 0
    other = descriptors[0].clone()
    other[n // 2 :] = descriptors[1][n // 2 :]
    f0 = learned.Features(keypoints.to(name), descriptors[0].to(name), (1000, 1000))
    f1 = learned.Features(keypoints[order].to(name), other[order].to(name), (1000, 1000))
    outputs = []
    model.lightglue.register_forward_hook(lambda _m, _i, out: outputs.append(out))
    matches = model.match(f0, f1)
    layers = outputs[0]["prune0"]  # layers each point went through
    assert layers.min() < layers.max(), "no point was pruned"
    assert len(matches) > 0.8 * n / 2
    right = matches[:, 0] == order.numpy()[matches[:, 1]]
    assert right[matches[:, 0] < n // 2].all()  # the points with a counterpart


@pytest.mark.parametrize("version", ["0.9.2", "0.9.3.dev", "0.10.0", "1.0"])
def test_supported_kornia(version):
    learned.check_kornia_version(version)


@pytest.mark.parametrize("version", ["0.8.3", "0.9.1"])
def test_old_kornia_is_refused(version):
    with pytest.raises(ImportError, match=r"0\.9\.2 or newer"):
        learned.check_kornia_version(version)


def test_pruning_thresholds():
    """kornia's own entries win; a device type it does not list gets CUDA's value."""
    from kornia.feature import LightGlue

    listed = LightGlue.pruning_keypoint_thresholds
    assert learned.pruning_thresholds("cpu", False) == listed
    assert learned.pruning_thresholds("other", True)["other"] == listed["flash"]
    assert learned.pruning_thresholds("other", False)["other"] == listed["cuda"]

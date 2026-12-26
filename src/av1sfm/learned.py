"""DISK + LightGlue baseline on a PyTorch device (Intel GPU, CUDA or CPU).

The paper's Table I compares against DISK [Tyszkiewicz et al. 2020] features
matched with LightGlue [Lindenberger et al. 2023] on a GPU, without giving
settings. We use kornia's ports of both (Apache-2.0): DISK with the `depth`
weights, non-maximum suppression window 5, no score threshold, at most
`max_keypoints` per image (hloc's DISK default, 5000); LightGlue with the
`disk_lightglue` weights and its default adaptive depth / width and match
threshold (0.1). Weights are downloaded on first use into PyTorch's hub cache.

LightGlue is kornia's own, with its early stopping and point pruning (kornia's
defaults: depth confidence 0.95, width confidence 0.99). On a GPU it runs in
mixed precision (kornia's `mp=True`: PyTorch's autocast, mostly float16) and
prunes an image above 1536 keypoints on Intel and CUDA GPUs, and always on
Apple's MPS; on the CPU it runs in float32 and always prunes. kornia 0.9.2 has no pruning threshold for device
types other than CPU, MPS and CUDA and raises a KeyError on an Intel GPU, so
`pruning_thresholds` adds one (docs/DEPENDENCY_ISSUES.md, entry 3).

Everything runs on the device: DISK's keypoint selection, LightGlue's layers,
pruning, dual softmax and match selection; only the final matches are copied to
the CPU. On Intel GPUs this needs GPU driver
(compute runtime) 26.31.39395 or newer (`devices.check_xpu_driver`): older
drivers return wrong results from `nonzero`, boolean-mask indexing and
softmax over more than 4096 elements (docs/DEPENDENCY_ISSUES.md,
eval/xpu_repro.py).

Keypoints are written to the COLMAP database with +0.5 px (DISK returns pixel
indices; COLMAP puts the centre of the top-left pixel at (0.5, 0.5)). Raw
matches then go through COLMAP's geometric verification like every other method.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .devices import check_xpu_driver, import_torch

if TYPE_CHECKING:  # PyTorch and kornia are optional
    from collections.abc import Callable

    import torch

MAX_KEYPOINTS = 5000
MIN_KORNIA = (0, 9, 2)  # tested; 0.8.3 ignores `mp` outside CUDA

# DISK's `depth` weights, as kornia downloads them (same file at both URLs).
DISK_FILE = "depth-save.pth"
DISK_SHA256 = "9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe"
DISK_URLS = (
    f"https://huggingface.co/kornia/disk/resolve/main/{DISK_FILE}",
    f"https://raw.githubusercontent.com/cvlab-epfl/disk/master/{DISK_FILE}",
)
DOWNLOAD_TIMEOUT = 30.0  # seconds a connection or read may stall (kornia's default)


@dataclass
class Features:
    keypoints: torch.Tensor  # (n, 2) float on the device, DISK convention (pixel indices)
    descriptors: torch.Tensor  # (n, 128) float on the device
    size: tuple[int, int]  # (width, height)

    def colmap_keypoints(self) -> np.ndarray:
        return np.ascontiguousarray(self.keypoints.cpu().numpy() + 0.5, np.float32)


def _download_disk_weights(known: Callable[[bytes], bool]) -> bytes:
    """The first download from `DISK_URLS` that is the `known` file (4 MB).

    Not torch.hub.download_url_to_file: it has no timeout, so a server that
    stops responding would block it for good.
    """
    errors = []
    for url in DISK_URLS:
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:
                data = response.read()
        except (OSError, http.client.HTTPException) as e:  # includes timeouts
            errors.append(f"{url}: {e}")
            continue
        if known(data):
            return data
        errors.append(f"{url}: unexpected file (SHA-256 differs)")
    raise RuntimeError("could not get DISK's weights:\n" + "\n".join(errors))


def disk_weights() -> dict[str, torch.Tensor]:
    """DISK's `depth` weights (on the CPU), from PyTorch's hub cache or downloaded.

    The file is in the checkpoint format from before PyTorch 1.6, which
    PyTorch 2.16 loads only with `weights_only=False`. That can run code from
    the file, so exactly the bytes with the known SHA-256 are unpickled and
    nothing else (docs/DEPENDENCY_ISSUES.md, 15).
    """
    torch = import_torch()
    path = Path(torch.hub.get_dir()) / "checkpoints" / DISK_FILE

    def known(data: bytes) -> bool:
        return hashlib.sha256(data).hexdigest() == DISK_SHA256

    data = path.read_bytes() if path.is_file() else b""
    if not known(data):
        data = _download_disk_weights(known)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:  # never a partial `path`
            (Path(tmp) / DISK_FILE).write_bytes(data)
            os.replace(Path(tmp) / DISK_FILE, path)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)["extractor"]


def pruning_thresholds(device_type: str, mixed_precision: bool) -> dict[str, int]:
    """kornia's table of the number of keypoints above which LightGlue prunes,
    with CUDA's value for a device type that kornia does not list."""
    from kornia.feature import LightGlue

    default = 1536 if mixed_precision else 1024
    return {device_type: default, **LightGlue.pruning_keypoint_thresholds}


def check_kornia_version(version: str) -> None:
    if tuple(int(n) for n in re.findall(r"\d+", version)[:3]) < MIN_KORNIA:
        need = ".".join(map(str, MIN_KORNIA))
        raise ImportError(
            f"DISK + LightGlue needs kornia {need} or newer, found {version}: "
            f"uv pip install 'kornia>={need}'"
        )


class DiskLightGlue:
    """DISK features and LightGlue matching on `device`.

    `mixed_precision` (default: on a GPU) runs LightGlue under autocast, else in
    float32; `prune` enables LightGlue's point pruning.
    """

    def __init__(
        self,
        device,
        max_keypoints: int = MAX_KEYPOINTS,
        *,
        mixed_precision: bool | None = None,
        prune: bool = True,
    ):
        torch = import_torch()
        check_xpu_driver(device)
        try:
            import kornia
            from kornia.feature import DISK, LightGlue
            from kornia.feature.disk.detector import heatmap_to_keypoints
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "DISK + LightGlue needs kornia: uv pip install 'kornia>=0.9.2'"
            ) from e
        check_kornia_version(kornia.__version__)
        self.torch, self.device, self.max_keypoints = torch, device, max_keypoints
        self.heatmap_to_keypoints = heatmap_to_keypoints
        self.mixed_precision = device.type != "cpu" if mixed_precision is None else mixed_precision
        self.prune = prune
        self.disk = DISK().to(device).eval()  # as DISK.from_pretrained("depth")
        self.disk.load_state_dict(disk_weights())
        # `flash` is float16 attention on CUDA, which mixed precision includes.
        options = {"mp": self.mixed_precision, "flash": self.mixed_precision}
        if not prune:
            options["width_confidence"] = -1
        self.lightglue = LightGlue("disk", **options).to(device).eval()
        self.lightglue.pruning_keypoint_thresholds = pruning_thresholds(
            device.type, self.mixed_precision
        )

    def extract(self, image: Path) -> Features:
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(image)
        torch = self.torch
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w = rgb.shape[:2]
        t = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        t = torch.nn.functional.pad(t, (0, -w % 16, 0, -h % 16))  # DISK needs multiples of 16
        with torch.inference_mode():
            heatmap, dense = self.disk.heatmap_and_dense_descriptors(t)
            kp = self.heatmap_to_keypoints(
                heatmap[:, :, :h, :w], n=self.max_keypoints, window_size=5
            )[0]
            xy = kp.xys
            flat = xy[:, 1] * dense.shape[-1] + xy[:, 0]
            desc = dense[0].flatten(1).index_select(1, flat).T
            desc = torch.nn.functional.normalize(desc, dim=-1)
        return Features(xy.float(), desc.float(), (w, h))

    def match(self, f0: Features, f1: Features) -> np.ndarray:
        """Raw matches (k, 2) uint32, indices into f0 / f1."""
        if len(f0.keypoints) == 0 or len(f1.keypoints) == 0:
            return np.zeros((0, 2), np.uint32)
        torch = self.torch
        data = {
            name: {
                "keypoints": f.keypoints[None],
                "descriptors": f.descriptors[None],
                "image_size": torch.tensor([f.size], device=self.device),
            }
            for name, f in (("image0", f0), ("image1", f1))
        }
        with torch.inference_mode():
            matches = self.lightglue(data)["matches"][0]
        return matches.cpu().numpy().astype(np.uint32)

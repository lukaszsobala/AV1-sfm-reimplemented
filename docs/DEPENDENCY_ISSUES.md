# Dependency issues and workarounds

Problems found in the libraries and drivers av1sfm depends on while building
and evaluating it, what they cause, and how av1sfm deals with them. Bugs come
first. Behaviours that are documented or intended upstream, but change
results in ways that are easy to miss, follow them.

| # | Component | Problem | Kind | av1sfm |
|---|---|---|---|---|
| 1 | Intel GPU compute runtime 26.05.37020 | `nonzero` and boolean-mask indexing on large tensors return too few elements | bug, fixed in 26.31.39395 | Requires 26.31.39395 or newer |
| 2 | Intel GPU compute runtime 26.05.37020 | `softmax` and `log_softmax` over more than 4096 elements are wrong | bug, fixed in 26.31.39395 | Requires 26.31.39395 or newer |
| 3 | kornia 0.8.3, 0.9.2 | `LightGlue` raises `KeyError: 'xpu'` on any device but CPU, MPS and CUDA | bug | Own threshold for such devices |
| 4 | kornia 0.8.3 (0.9: float16 only) | LightGlue's fast attention path is CUDA-only | limitation | Mixed precision (`mp=True`) on any GPU |
| 5 | kornia 0.8.3 | `LightGlue` prints to stdout | nuisance, fixed in 0.9 | Statistics written to a file |
| 6 | COLMAP 4.2.1 | Default SIFT matcher is approximate; result depends on thread count and run | behaviour | GPU exact matcher; documented |
| 7 | COLMAP 4.2.1 | Geometric verification is not deterministically seeded | behaviour | Documented |
| 8 | COLMAP 4.2.1 | Default mapper settings fail on forward motion; intrinsics refinement collapses MV reconstructions | behaviour | Settings in ASSUMPTIONS.md R5 |
| 9 | FFmpeg `av1_vaapi` | `-q:v` is not the AV1 qindex | pitfall | `-global_quality` |
| 10 | Mesa ANV (Lunar Lake) | Vulkan Video AV1 encode not exposed | driver limitation | VA-API or QSV |
| 11 | libaom, SVT-AV1 | Low-delay settings still use references other than the previous frame | behaviour | Each MV follows its real reference |
| 12 | SVT-AV1 2.x (Ubuntu 26.04) | Rejects odd frame sizes in 4:2:0 | limitation | One repeated column / row of padding |
| 13 | pycolmap 4.2.1 wheel | "BLAS : Bad memory unallocation!" at interpreter exit | nuisance | None needed; results and exit status unaffected |
| 14 | kornia 0.8.3 | DISK drops an image's weakest keypoint when it has no more maxima than the keypoint limit | bug, fixed in 0.9 | Use kornia 0.9 or newer; older results have one keypoint fewer on such images |
| 15 | kornia 0.9.2 with PyTorch 2.16 | `DISK.from_pretrained` fails: the weights are in a checkpoint format that PyTorch no longer loads safely | incompatibility, fixed in kornia after 0.9.2 | Own loader, which checks the file's SHA-256, until the next kornia release |

## Intel GPU compute runtime (PyTorch XPU)

**Bugs 1 and 2 are in the GPU driver, not in PyTorch, and are fixed in compute
runtime 26.31.39395.** With the same PyTorch 2.14.1 XPU wheel, the same
machine and the driver from Intel's graphics PPA (`ppa:kobuk-team/intel-graphics`,
`intel-opencl-icd` and `libze-intel-gpu1` 26.31.39395.14; Level Zero driver
version 1.17.39395), `eval/xpu_repro.py` finds no problem: every `nonzero` and
`x[mask]` count equals the CPU's, and `softmax` and `log_softmax` over 4097
and 5000 elements agree with the CPU to 3·10⁻⁷. av1sfm therefore runs
everything on the GPU and requires that version: `DiskLightGlue` raises an
error on an Intel GPU whose driver build is older
(`av1sfm.devices.check_xpu_driver`). Earlier versions of av1sfm worked around
both bugs as described below; results in `results/lunar-lake/` from before
2026-10-04 were computed with those workarounds on the old driver, and the
GPU gave the same matches as the CPU.

The bugs as found on the old driver:

**Environment:** PyTorch 2.14.1 XPU wheel (`download.pytorch.org/whl/xpu`),
Python 3.14, Intel Core Ultra (Lunar Lake) with integrated Arc graphics
(`torch.xpu.get_device_name()`: "Intel(R) Arc(TM) Graphics"), Ubuntu 26.04,
GPU compute runtime from the Ubuntu archive (`intel-opencl-icd`, `libze-intel-gpu1` 26.05.37020). `torch.xpu.get_device_properties()`:
platform "Intel(R) oneAPI Unified Runtime over Level-Zero V2", driver version
1.14.37020, device version 20.4.4, 64 EUs.

`eval/check_device.py` found these by running every LightGlue module and the
operations inside them on the GPU and on the CPU with identical inputs.
`eval/xpu_repro.py` reproduces both with PyTorch alone and random inputs,
and prints the driver version. They were not reported upstream; the newer
driver fixes them.

Operations that were **correct** on the same machine (maximum relative
difference to the CPU): `scaled_dot_product_attention` (3·10⁻⁶ in float32,
4·10⁻⁴ in float16), `Linear`, `LayerNorm`, `GELU`, convolutions (DISK's score
map), `logsumexp`, `max` and `sum` over 5000 elements, transposed copies,
and matrix products summing over 5000 elements (≤ 4·10⁻⁶).

### 1. `nonzero` and boolean-mask indexing on large tensors return too few elements

On the GPU, `mask.nonzero()` and `x[mask]` on large tensors return far fewer
elements than the mask contains, while `mask.sum()` on the same mask is
correct. A random 1-D mask is handled correctly with 4,096 and 65,536 elements
(155 and 2,625 true), but with 479,232 elements `nonzero` returns 78 indices
for 19,051 true entries.
`eval/xpu_repro.py` builds the mask that kornia's DISK keypoint selection uses
(non-maximum suppression on a 384×1248 = 479,232-pixel score map) from random
data:

| Seed | `mask.sum()` (CPU and GPU) | `nonzero()` and `x[mask]` on the GPU |
|---|---:|---:|
| 0 | 19,195 | 148 |
| 1 | 19,211 | 136 |
| 2 | 19,280 | 112 |

The two wrong results need not even agree with each other. In kornia's DISK,
which uses both on the same mask, they did not:

```
kornia/feature/disk/detector.py, line 49, in heatmap_to_keypoints
    xy = xy[mask]
IndexError: The shape of the mask [1312] at index 0 does not match the shape of the indexed tensor [2166, 2] at index 0
```

In LightGlue's match selection, indices built this way triggered device-side
asserts, followed by a lost device and an abort at exit:

```
torch-xpu-ops/src/ATen/native/xpu/sycl/Indexing.h:622: operator(): global id: [185,0,0], local id: [185,0,0]
Assertion `index >= -sizes_[i] && index < sizes_[i] && "index out of bounds"` failed.
...
UR_RESULT_ERROR_DEVICE_LOST
```

**Former workaround** (until 2026-10-04): no boolean indexing on the GPU.
DISK's keypoints were selected on the CPU from the score map; LightGlue's point
pruning and final match selection computed index lists on the CPU, and the
GPU gathered with `index_select`.

### 2. `softmax` and `log_softmax` over more than 4096 elements are wrong

Along a dimension of more than 4096 elements, `softmax` and `log_softmax`
return wrong values. Rows of n elements, maximum relative difference to the
CPU on random inputs:

| n | `softmax` | `log_softmax` |
|---:|---:|---:|
| 4096 | 2.6·10⁻⁷ (correct) | 6.8·10⁻⁸ (correct) |
| 4097 | 496 | 0.97 |
| 5000 | 1.00 | 1.00 |

Matrix products are not affected: `softmax(S) @ V` summing over 5000 elements
is correct (3·10⁻⁶) when the softmax is computed on the CPU, and wrong
(0.06–0.8, varying between runs) when it is computed on the GPU, whether
written with `@`, a batched `matmul` or `einsum`. `logsumexp`, `max` and `sum` over the same rows are correct, and so
is `scaled_dot_product_attention`, whose fused kernel computes the softmax
itself.

Attention between two images with 5000 keypoints each takes a softmax over
5000 elements. This broke kornia's LightGlue cross-attention, which writes the
softmax out explicitly on non-CUDA devices: matches were wrong from the first
layer (3,967 matches on the CPU against 44 on the GPU, none in common). It
also broke LightGlue's final assignment (its dual softmax). Our first
diagnosis, inside LightGlue, blamed the matrix products that follow the
softmax; the minimal reproduction separated the two.

**Former workarounds** (until 2026-10-04): the dual softmax was written as
`x - logsumexp(x)`, with reductions over the last dimension of contiguous
tensors. Attention ran through `scaled_dot_product_attention`, which is
mathematically identical; kornia 0.9 does the same on every device (problem 4). Exact SIFT matching uses neither operation, and every selected
product is re-checked in integer arithmetic on each run.

With these workarounds and the one for bug 1, DISK + LightGlue on the Intel
GPU gave the same matches as on the CPU (3,969 of 3,969 on a KITTI pair in
float32; 2,666 of 2,666 with float16 attention and pruning). On driver
26.31.39395 without workarounds, `eval/check_device.py` on KITTI frames 0 and
1 gives the same 5,000 DISK keypoints on both devices and identical LightGlue
matches in all four settings (3,969 in float32 or float16 without pruning,
3,967 with pruning).

## kornia 0.8.3 and 0.9.2

### 3. `LightGlue` fails on devices other than CPU, MPS and CUDA

`LightGlue._forward` always calls `pruning_min_kpts(device)`, which looks the
device type up in `pruning_keypoint_thresholds = {"cpu": -1, "mps": -1,
"cuda": 1024, "flash": 1536}`. Any other device fails before matching starts,
even with pruning disabled:

```python
LightGlue("disk").pruning_min_kpts(torch.device("xpu"))  # KeyError: 'xpu'
```

kornia 0.9.2 still has this bug.

**Workaround:** `DiskLightGlue` adds an entry for the device type to its
model's `pruning_keypoint_thresholds` (`pruning_thresholds`), with CUDA's values: 1536 keypoints in
mixed precision, else 1024. A default for unlisted device types is proposed
upstream in [kornia #7164](https://github.com/kornia/kornia/pull/7164). Until
2026-12-26 av1sfm ran kornia's layers in a forward pass of its own.

### 4. Fast attention only on CUDA

kornia (like the original LightGlue) runs attention in float16 through
`scaled_dot_product_attention` only when `device.type == "cuda"`. Elsewhere,
self-attention runs in float32, and cross-attention builds the full similarity
matrix with `einsum` and applies two softmaxes. On the CPU, kornia's forward
pass took 4.6–12 s per KITTI pair against 1.1–2.2 s for the same computation
through `scaled_dot_product_attention`. On Intel GPUs with the old driver it also
triggered bug 2. kornia 0.9 runs cross-attention through
`scaled_dot_product_attention` on every device as well, but still only in
float16 on CUDA.

**What av1sfm does:** on a GPU it runs kornia's LightGlue with `mp=True`, which
puts the whole network under PyTorch's autocast (float16 on Intel GPUs), not
only the attention. This needs kornia 0.9.2 or newer (the tested version;
0.8.3 ignores `mp` outside CUDA), and `DiskLightGlue` refuses older ones. Until
2026-12-26 it ran float16 attention in a forward pass
of its own, which was slower: 212 s against 136 s for matching and verification
on 117 KITTI frames ([RESULTS.md](RESULTS.md)). Float32 without pruning had
taken 1,037 s, with practically the same matches and reconstruction.

### 5. `LightGlue` prints to stdout

The constructor prints `Loaded LightGlue model`, so a script cannot write
machine-readable output to stdout. `eval/run_lightglue.py` writes its
statistics with `--stats FILE`. kornia 0.9 no longer prints.

### 14. DISK drops the weakest keypoint below the keypoint limit

kornia 0.8.3's `heatmap_to_keypoints(heatmap, n)` keeps the scores strictly
above the (n+1)-th largest, or above the smallest when an image has n maxima
or fewer, so such an image loses its weakest keypoint. kornia 0.9 applies the
limit only when there are more than n maxima. On KITTI 00 (117 frames,
n = 5000), 106 images gained exactly that one keypoint and kept every other
one; the sequential reconstruction went from 44,202 to 44,271 points
(0.893 → 0.896 px, 117/117 registered), within run-to-run variation.

### 15. DISK's weights do not load with PyTorch 2.16

kornia loads weights with `torch.load(..., weights_only=True)`. DISK's
`depth-save.pth` is in the checkpoint format from before PyTorch 1.6, which
PyTorch 2.15 still accepts in that mode and 2.16 refuses:

```
UnpicklingError: Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format
```

Both of kornia's sources (Hugging Face and the DISK repository) serve the same
file, so `DISK.from_pretrained("depth")` fails with either.

**Workaround:** `av1sfm.learned.disk_weights` loads the file with
`weights_only=False`. Because that can run code contained in the file, it
first checks the file's SHA-256 (`9c2ee4de…c07abe`) and unpickles nothing else.

**Upstream:** the same problem affected other kornia models
([kornia #7127](https://github.com/kornia/kornia/issues/7127)). It was fixed
on 2026-12-25 by [kornia #7147](https://github.com/kornia/kornia/pull/7147),
which downloads safetensors copies of the weights instead. The fix is not in
kornia 0.9.2. Once a release contains it, av1sfm can require that release, go
back to `DISK.from_pretrained("depth")` and drop `disk_weights`.

With PyTorch 2.16.0 the results are those of 2.15.0: on KITTI 00 frames 0 and
1, the same 5,000 DISK keypoints per image and the same LightGlue matches, on
the CPU (3,967) and on the Lunar Lake GPU (3,969).

## COLMAP / pycolmap 4.2.1

### 6. The default SIFT matcher is approximate and not reproducible

COLMAP's CPU matcher defaults to an approximate nearest-neighbour search
(`cpu_brute_force_matcher = false`). Its matches depend on the thread count:
KITTI 00, 117 frames, sequential matching, raw matches per image on a 4-core
machine: 17,218 with 4 threads, 17,179 with 8, 17,126 with 16; the exact
search gives 17,457. On an 8-thread laptop the result also varied from run to
run (15.6–16.0 k), and 10 % of the sequential pairs got different matches
from the exhaustive run for the same pair of images. The exact matcher is
about 40× slower (1,348 s against 33 s).

**What av1sfm does:** the baselines keep COLMAP's default, as the paper does,
and `eval/run_sift.py --num-threads N` fixes the thread count. `--matcher
exact` runs the exact search on a GPU with PyTorch: the same matches as
COLMAP's exact matcher, pair for pair (1,021,246 raw matches over 1,115 pairs),
in 16.1 s on the Lunar Lake GPU, including verification. ASSUMPTIONS.md R4.

### 7. Geometric verification is not deterministically seeded

COLMAP's verification of two identical match sets kept 1,002,714 and
1,002,709 inliers. Differences of this size between runs are noise. av1sfm's
own pairwise scoring is seeded and takes the median of three runs
(ASSUMPTIONS.md G6).

### 8. Mapper defaults and forward motion

With the default `init_max_forward_motion = 0.95`, the mapper never finds an
initial image pair on KITTI's forward drive. With COLMAP's default intrinsics
refinement, several motion-vector databases collapse to two registered images:
the first bundle adjustment drives the radial distortion to implausible values
and COLMAP rejects the camera. This happens when the mapper starts from two
neighbouring frames, which is partly random. The evaluation uses
`init_max_forward_motion = 1.0`, `init_min_tri_angle = 4`, and reports both
fixed and refined intrinsics (ASSUMPTIONS.md R5). av1sfm lets COLMAP try
another initial pair (`multiple_models`, COLMAP's default; off in av1sfm until
2026-12-26) and writes the largest model first.

## Video encoding

### 9. FFmpeg `av1_vaapi`: `-q:v` is not the AV1 qindex

For `av1_vaapi`, `-q:v 128` sets FFmpeg's QSCALE flag, and the value is then
divided by `FF_QP2LAMBDA`, which encodes at a different quality than intended.
`-global_quality 128` sets the qindex itself. The keyframe's qindex is further
scaled by FFmpeg's default `i_qfactor` (0.8). av1sfm uses `-global_quality`
(ASSUMPTIONS.md E5f).

### 10. Vulkan Video AV1 encode not exposed on Lunar Lake

With Mesa ANV 26.0.8 from the Ubuntu 26.04 archive, FFmpeg's
`av1_vulkan` stops at "Device does not support the VK_KHR_video_encode_queue
extension". The same Lunar Lake GPU encodes AV1 through VA-API and QSV, so
this is a driver limitation. `av1sfm encoders` reports it, and `--encoder
auto` falls through to QSV or VA-API (ASSUMPTIONS.md E5b). Mesa 26.0.8's
`libvulkan_intel.so` contains `VK_KHR_video_encode_av1`, but does not expose
it on Lunar Lake, not even with `ANV_DEBUG=video-encode` (which does expose
the decode extensions). A newer Mesa may enable it; check with
`vulkaninfo | grep encode_av1`.

### 11. Low-delay encodes still reference older frames

The paper assumes all motion vectors point to the previous frame. libaom's
realtime mode keeps at least three reference slots, so 2.3 % of its motion
vectors on KITTI point further back (up to 80 frames). SVT-AV1's real-time
mode uses temporal layers even with a low-delay prediction structure (51 % to
the previous frame, 19 % two-reference blocks), and `hierarchical-levels=2`
did not change that. VA-API sends 7.4 % to the frame before the previous one.
av1sfm attaches every motion vector to its actual reference frame, through the
decoder's reference order hints; `--prev-only` keeps only those to the
previous frame (ASSUMPTIONS.md E3, E5a).

### 12. SVT-AV1 2.x rejects odd frame sizes

Ubuntu 26.04's SVT-AV1 (2.3) stops with "Source Width must be even for
YUV_420 colorspace" on KITTI (1241 × 376) and on the 321 × 181 test clip;
SVT-AV1 4.2, built by `scripts/build_ffmpeg.sh`, accepts them. For `svtav1`
an odd width or height is padded by one repeated column or row, and the
decoded frame is clamped back to the image size (ASSUMPTIONS.md E6).

## Runtime

### 13. OpenBLAS message at exit

A process that runs pycolmap's SIFT extraction, COLMAP's own SIFT matcher
and the mapper sometimes prints `BLAS : Bad memory unallocation!` once to
three times as it exits, after all work is done (seen in
`tests/test_reconstruct.py::test_sift_matcher[colmap]`, 2 of 3 runs). The
exit status is 0 and results are complete. The pycolmap wheel links its own
OpenBLAS statically next to NumPy's, which is the likely cause; the exact
matcher path did not show it.

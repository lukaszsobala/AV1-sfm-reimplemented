"""Sparse reconstruction (camera poses and 3D points) from a prepared COLMAP database.

The same mapper settings are used for every matching method:

  incremental  COLMAP's incremental mapper with its default settings, which
               include trying another initial pair if a model stays small,
               except for two that cost time but not accuracy (docs/RESULTS.md,
               measured on KITTI with exact SIFT and MV databases):
                 * global bundle adjustments skip redundant 3D points
                   (`ba_global_ignore_redundant_points3D`; `prune=False` is
                   COLMAP's default). Dense MV tracks add more than 10 % new
                   points with almost every image, which triggers a global
                   bundle adjustment after nearly every registration;
                   13-36 % faster.
                 * one local bundle adjustment per registered image instead
                   of up to two (`ba_local_max_refinements`;
                   `local_refinements=2` is COLMAP's default); another 13-27 % faster.
               `global_ratio` > 1.1 (COLMAP's `ba_global_frames_ratio` and
               `ba_global_points_ratio`) runs global bundle adjustments less
               often: 1.2 is another 9-18 % faster; the trajectory error was
               2 % higher on one of three KITTI tests.
  global       COLMAP's global mapper (GLOMAP): faster, but on KITTI it gives
               3-12 % fewer points and slightly worse poses.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

import pycolmap


def incremental_options(
    *,
    num_threads: int = -1,
    init_max_forward_motion: float = 0.95,
    init_min_tri_angle: float = 16.0,
    fix_intrinsics: bool = False,
    prune: bool = True,
    local_refinements: int = 1,
    global_ratio: float = 1.1,
) -> pycolmap.IncrementalPipelineOptions:
    """Options of COLMAP's incremental mapper.

    `init_max_forward_motion` (COLMAP default 0.95) rejects initial pairs whose
    baseline is mostly along the optical axis; forward-driving sequences such
    as KITTI need 1.0 or no initial pair is ever accepted. For the same reason
    their short-baseline pairs rarely reach the default 16 degree initial
    triangulation angle (COLMAP relaxes it by halving).

    `fix_intrinsics` keeps the shared camera at its (calibrated) initial value.
    With COLMAP's default refinement, a short-baseline initial pair can drive
    the SIMPLE_RADIAL distortion to |k| >> 1 in the first bundle adjustment;
    COLMAP then treats the camera as bogus and registers nothing else. The
    choice of the pair is partly random. With `multiple_models` (COLMAP's
    default, kept here) it then starts another model from another pair.
    """
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = num_threads
    opts.multiple_models = True
    opts.mapper.init_max_forward_motion = init_max_forward_motion
    opts.mapper.init_min_tri_angle = init_min_tri_angle
    opts.mapper.ba_global_ignore_redundant_points3D = prune
    opts.ba_local_max_refinements = local_refinements
    opts.ba_global_frames_ratio = opts.ba_global_points_ratio = global_ratio
    if fix_intrinsics:
        opts.ba_refine_focal_length = False
        opts.ba_refine_principal_point = False
        opts.ba_refine_extra_params = False
    return opts


def global_options(
    *, num_threads: int = -1, fix_intrinsics: bool = False, tracks_per_view: int | None = None
) -> pycolmap.GlobalPipelineOptions:
    """COLMAP's global mapper (GLOMAP) with its defaults and one shared model.

    `tracks_per_view` positions the cameras with that many tracks per image
    instead of all of them; every track is triangulated afterwards.
    """
    opts = pycolmap.GlobalPipelineOptions()
    opts.num_threads = num_threads
    opts.multiple_models = False
    if tracks_per_view is not None:
        opts.mapper.track_required_tracks_per_view = tracks_per_view
    if fix_intrinsics:
        ba = opts.mapper.bundle_adjustment
        ba.refine_focal_length = ba.refine_principal_point = ba.refine_extra_params = False
    return opts


def run_mapper(
    database: str | Path,
    image_dir: str | Path,
    out_dir: str | Path,
    *,
    mapper: Literal["incremental", "global"] = "incremental",
    fix_intrinsics: bool = False,
    init_max_forward_motion: float = 0.95,
    init_min_tri_angle: float = 16.0,
    prune: bool = True,
    local_refinements: int = 1,
    global_ratio: float = 1.1,
    global_tracks_per_view: int | None = None,
) -> dict[int, pycolmap.Reconstruction]:
    """Reconstruct; models are written to `out_dir/<index>`, the largest first."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if mapper == "global":
        gopts = global_options(
            fix_intrinsics=fix_intrinsics, tracks_per_view=global_tracks_per_view
        )
        return pycolmap.global_mapping(database, image_dir, out_dir, gopts)
    if mapper != "incremental":
        raise ValueError(f"mapper must be 'incremental' or 'global', got {mapper!r}")
    opts = incremental_options(
        init_max_forward_motion=init_max_forward_motion,
        init_min_tri_angle=init_min_tri_angle,
        fix_intrinsics=fix_intrinsics,
        prune=prune,
        local_refinements=local_refinements,
        global_ratio=global_ratio,
    )
    recs = pycolmap.incremental_mapping(database, image_dir, out_dir, opts)
    return _largest_first(recs, Path(out_dir))


def _largest_first(
    recs: dict[int, pycolmap.Reconstruction], out_dir: Path
) -> dict[int, pycolmap.Reconstruction]:
    """Renumber the models and their folders by registered images, so that 0 is
    the reconstruction and not, say, a failed first attempt with two images.
    COLMAP's folders stay in place until all the new ones are written."""
    ordered = sorted(recs.values(), key=lambda r: r.num_reg_images(), reverse=True)
    if ordered == list(recs.values()):
        return recs
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        for i, rec in enumerate(ordered):
            (Path(tmp) / f"new{i}").mkdir()
            rec.write(Path(tmp) / f"new{i}")
        for i in range(len(ordered)):
            (out_dir / str(i)).rename(Path(tmp) / f"old{i}")
            (Path(tmp) / f"new{i}").rename(out_dir / str(i))
    return dict(enumerate(ordered))


def largest_model(recs: dict[int, pycolmap.Reconstruction]) -> tuple[int, pycolmap.Reconstruction]:
    """(index, model) with the most registered images."""
    k = max(recs, key=lambda i: recs[i].num_reg_images())
    return k, recs[k]


def model_stats(rec: pycolmap.Reconstruction) -> dict:
    return {
        "registered_images": rec.num_reg_images(),
        "points3D": rec.num_points3D(),
        "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
        "mean_track_length": rec.compute_mean_track_length(),
        "mean_observations_per_image": rec.compute_mean_observations_per_reg_image(),
        "camera": rec.cameras[next(iter(rec.cameras))].params.tolist(),
    }

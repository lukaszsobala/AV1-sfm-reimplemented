"""The mapper's retry and model order (av1sfm.mapping)."""

from __future__ import annotations

import pycolmap
import pytest

from av1sfm import mapping


def model(num_images: int) -> pycolmap.Reconstruction:
    opts = pycolmap.SyntheticDatasetOptions()
    opts.num_rigs, opts.num_cameras_per_rig = 1, 1
    opts.num_frames_per_rig, opts.num_points3D = num_images, 20
    return pycolmap.synthesize_dataset(opts)


def test_a_failed_model_is_retried():
    """COLMAP starts another model from another initial pair."""
    assert mapping.incremental_options().multiple_models


@pytest.mark.parametrize("sizes", [(2, 9), (9, 2), (2, 5, 9), (7,), ()])
def test_the_largest_model_is_written_first(tmp_path, monkeypatch, sizes):
    models = {i: model(n) for i, n in enumerate(sizes)}

    def mapper(_database, _images, out_dir, _options):
        for i, rec in models.items():
            (out_dir / str(i)).mkdir()
            rec.write(out_dir / str(i))
        return dict(models)

    monkeypatch.setattr(pycolmap, "incremental_mapping", mapper)
    recs = mapping.run_mapper("db", "images", tmp_path)
    expected = sorted(sizes, reverse=True)
    assert [recs[i].num_reg_images() for i in range(len(recs))] == expected
    assert sorted(p.name for p in tmp_path.iterdir()) == [str(i) for i in range(len(sizes))]
    for i, n in enumerate(expected):
        assert pycolmap.Reconstruction(tmp_path / str(i)).num_reg_images() == n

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


def test_a_failed_write_keeps_the_models(tmp_path, monkeypatch):
    class Unwritable:
        def __init__(self, num_images):
            self.num_images = num_images

        def num_reg_images(self):
            return self.num_images

        def write(self, _path):
            raise OSError("disk full")

    def mapper(_database, _images, out_dir, _options):
        for i in (0, 1):
            (out_dir / str(i)).mkdir()
            (out_dir / str(i) / "model").write_text(f"model {i}")
        return {0: Unwritable(2), 1: Unwritable(9)}

    monkeypatch.setattr(pycolmap, "incremental_mapping", mapper)
    with pytest.raises(OSError, match="disk full"):
        mapping.run_mapper("db", "images", tmp_path)
    assert {p.name: (p / "model").read_text() for p in tmp_path.iterdir()} == {
        "0": "model 0",
        "1": "model 1",
    }

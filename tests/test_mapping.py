"""The mapper's retry and model order (av1sfm.mapping)."""

from __future__ import annotations

import shutil
from pathlib import Path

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


def models_in(out: Path) -> list[Path]:
    return [p.parent for p in out.rglob("images.bin")]


def test_an_interrupted_reordering_keeps_the_models(tmp_path, monkeypatch):
    models = {i: model(n) for i, n in enumerate((2, 5, 9))}
    for i, rec in models.items():
        (tmp_path / str(i)).mkdir()
        rec.write(tmp_path / str(i))
    rename = Path.rename

    for fail_at in range(6):  # three renames away, three back
        out = tmp_path.parent / f"{tmp_path.name}-{fail_at}"
        shutil.copytree(tmp_path, out)
        calls = []

        def interrupted(self, target, calls=calls, fail_at=fail_at):
            calls.append(target)
            if len(calls) > fail_at:
                raise KeyboardInterrupt
            return rename(self, target)

        with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
            m.setattr(Path, "rename", interrupted)
            mapping._largest_first(dict(models), out)
        sizes = [pycolmap.Reconstruction(p).num_reg_images() for p in models_in(out)]
        assert sorted(sizes) == [2, 5, 9]

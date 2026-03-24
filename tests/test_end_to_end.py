import runpy
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import torch

from pedseggin import apply_model
from pedseggin.label_mappings import PEDIATRIC_CT_LABELS_BY_INDEX


class FakeInferenceInput:
    name: str = "input_0"


class FakeSession:
    def __init__(self, model_path: str | Path, providers: list[str]) -> None:
        self.model_path = model_path
        self.providers = providers

    def get_inputs(self) -> list[FakeInferenceInput]:
        return [FakeInferenceInput()]

    def run(
        self, output_names: list[str], feed_dict: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        input_tensor = next(iter(feed_dict.values()))
        logits = np.concatenate(
            [1.0 - input_tensor, input_tensor],
            axis=1,
        ).astype(np.float32)
        return [logits]


class FakeSlidingWindowInferer:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __call__(
        self,
        inputs: torch.Tensor,
        network: Any,
    ) -> torch.Tensor:
        return network(inputs)


@pytest.fixture
def input_image(tmp_path: Path) -> Path:
    image_data = np.linspace(0.0, 1.0, num=64, dtype=np.float32).reshape((4, 4, 4))
    image = nib.Nifti1Image(image_data, np.eye(4))
    image_path = tmp_path / "image.nii.gz"
    nib.save(image, image_path)
    return image_path


def test_cli_pipeline_writes_expected_mask(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    input_image: Path,
) -> None:
    output_path = tmp_path / "mask.nii.gz"
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fake-model")

    monkeypatch.setattr(apply_model.ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(apply_model.ort, "get_device", lambda: "CPU")
    monkeypatch.setattr(apply_model, "SlidingWindowInferer", FakeSlidingWindowInferer)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pedseggin",
            "--image_path",
            str(input_image),
            "--model_path",
            str(model_path),
            "--output_path",
            str(output_path),
            "--patch_size",
            "(4, 4, 4)",
        ],
    )

    apply_model.main()

    written_image = nib.load(output_path)
    written_mask = written_image.get_fdata().astype(np.uint8)
    source_image = nib.load(input_image).get_fdata()
    expected_mask = (source_image >= np.median(source_image)).astype(np.uint8)

    np.testing.assert_array_equal(written_mask, expected_mask)
    np.testing.assert_array_equal(written_image.affine, np.eye(4))


def test_module_entrypoint_delegates_to_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    monkeypatch.setattr(apply_model, "main", lambda: calls.append("called"))

    runpy.run_module("pedseggin", run_name="__main__")

    assert calls == ["called"]


def test_normalize_tensor_scales_values_between_zero_and_one() -> None:
    image_tensor = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)

    normalized = apply_model.normalize_intensity_tensor(image_tensor)

    assert torch.isclose(normalized.min(), torch.tensor(0.0))
    assert normalized.max() > 1.0
    assert torch.isclose(
        torch.quantile(normalized, torch.tensor(0.995)), torch.tensor(1.0)
    )


def test_load_image_raises_for_missing_file(tmp_path: Path) -> None:
    missing_path = Path(tmp_path / "missing_image.nii.gz")

    with pytest.raises(ValueError, match="Image not found"):
        apply_model.load_image_from_disk(missing_path)


def test_load_image_returns_model_tensor_and_metadata(input_image: Path) -> None:
    image_tensor, image_metadata = apply_model.load_image_from_disk(input_image)

    expected_tensor = torch.from_numpy(
        nib.load(input_image).get_fdata().astype(np.float32)
    )
    expected_tensor = expected_tensor.permute(2, 1, 0)[None, None, :, :, :]

    np.testing.assert_array_equal(
        image_tensor.numpy(),
        expected_tensor.numpy(),
    )
    np.testing.assert_array_equal(image_metadata["affine"], np.eye(4))


def test_label_mapping_exposes_expected_organs() -> None:
    assert PEDIATRIC_CT_LABELS_BY_INDEX[0] == "Background"
    assert PEDIATRIC_CT_LABELS_BY_INDEX[17] == "Liver"
    assert len(PEDIATRIC_CT_LABELS_BY_INDEX) == 30

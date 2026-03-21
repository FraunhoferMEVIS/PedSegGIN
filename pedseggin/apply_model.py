import argparse
import ast
import os
from collections.abc import Callable
from typing import cast

import nibabel as nib
import numpy as np
import onnxruntime as ort
import torch
from monai.inferers import SlidingWindowInferer
from nibabel.nifti1 import Nifti1Image


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate segmentation mask using ONNX model"
    )
    parser.add_argument(
        "--image_path", type=str, required=True, help="Path to the input image"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the ONNX model"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="output_mask.nii",
        help="Path to save the output mask",
    )
    parser.add_argument(
        "--patch_size",
        type=ast.literal_eval,
        default="(96, 96, 96)",
        help="Patch size to use for model inference",
    )
    return parser.parse_args()


def load_onnx_model(model_path: str) -> ort.InferenceSession:
    inference_session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return inference_session


def run_onnx_inference(
    inference_session: ort.InferenceSession, input_tensor: np.ndarray
) -> np.ndarray:
    model_input_name = inference_session.get_inputs()[0].name
    model_output = inference_session.run(["output_0"], {model_input_name: input_tensor})[0]
    if not isinstance(model_output, np.ndarray):
        raise TypeError("Expected ONNX model output_0 to be a NumPy array")
    return model_output


def create_monai_inference_adapter(
    inference_session: ort.InferenceSession,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap the ONNX session in the callable interface expected by MONAI inferers."""

    def monai_inference_adapter(input_patch: torch.Tensor) -> torch.Tensor:
        input_array = np.asarray(input_patch)
        output_array = run_onnx_inference(inference_session, input_array)
        output_tensor = torch.Tensor(output_array)
        return output_tensor

    return monai_inference_adapter


def load_nifti_image(image_path: str) -> Nifti1Image:
    if not os.path.exists(image_path):
        raise ValueError(f"Image not found at {image_path}")
    loaded_image = cast(Nifti1Image, nib.load(image_path))

    return loaded_image


def nifti_to_model_tensor(nifti_image: Nifti1Image) -> torch.Tensor:
    """Load voxel data into a channel-first 5D tensor expected by the inferer."""

    volume_tensor = torch.Tensor(nifti_image.get_fdata())
    volume_tensor = volume_tensor.permute(2, 1, 0)
    volume_tensor = volume_tensor[None, None, :, :, :]
    return volume_tensor


def normalize_intensity_tensor(
    image_tensor: torch.Tensor, lower_percentile: float = 0, upper_percentile: float = 99.5
) -> torch.Tensor:
    """Scale intensities using percentile clipping to match model preprocessing."""

    lower_bound = torch.quantile(image_tensor, lower_percentile / 100.0)
    upper_bound = torch.quantile(image_tensor, upper_percentile / 100.0)
    normalized_tensor = (image_tensor - lower_bound) / (upper_bound - lower_bound)
    return normalized_tensor


def run_sliding_window_inference(
    inference_session: ort.InferenceSession,
    input_image_tensor: torch.Tensor,
    patch_size: tuple[int, int, int] = (96, 96, 96),
) -> torch.Tensor:
    """Run sliding-window inference so large volumes can be processed patch by patch."""

    sliding_window_inferer = SlidingWindowInferer(
        roi_size=patch_size,
        sw_batch_size=1,
        overlap=0.5,
        mode="gaussian",
        sw_device="cpu",
        device="cpu",
        progress=True,
    )

    monai_inference_adapter = create_monai_inference_adapter(inference_session)
    model_output = sliding_window_inferer(
        inputs=input_image_tensor,
        network=monai_inference_adapter,
    )
    if not isinstance(model_output, torch.Tensor):
        raise TypeError("Expected sliding window inference to return a torch.Tensor")
    return model_output


def logits_to_segmentation_mask(logits: torch.Tensor) -> np.ndarray:
    """Convert class logits into a uint8 segmentation mask in NIfTI axis order."""

    segmentation_mask = logits.squeeze(dim=0)
    segmentation_mask = torch.argmax(segmentation_mask, dim=0).int()
    segmentation_mask = segmentation_mask.permute(2, 1, 0)
    segmentation_mask = segmentation_mask.to(dtype=torch.uint8)
    segmentation_mask = segmentation_mask.numpy()
    return segmentation_mask


def save_segmentation_mask(
    segmentation_mask: np.ndarray, affine_matrix: np.ndarray, output_path: str
) -> None:
    output_image = nib.Nifti1Image(segmentation_mask, affine_matrix)
    nib.save(output_image, output_path)


def main() -> None:
    cli_arguments = parse_arguments()

    print("ONNX runtime is executed on:", ort.get_device())
    print("Loading ONNX model...")
    inference_session = load_onnx_model(cli_arguments.model_path)

    print("Loading input image...")
    nifti_image = load_nifti_image(cli_arguments.image_path)
    image_tensor = nifti_to_model_tensor(nifti_image)
    normalized_image_tensor = normalize_intensity_tensor(image_tensor)

    print("Running inference...")
    model_output = run_sliding_window_inference(
        inference_session,
        normalized_image_tensor,
        patch_size=cli_arguments.patch_size,
    )

    print("Running postprocessing and save image...")
    segmentation_mask = logits_to_segmentation_mask(model_output)
    save_segmentation_mask(
        segmentation_mask,
        nifti_image.affine,
        cli_arguments.output_path,
    )
    print(f"Segmentation mask saved to {cli_arguments.output_path}")


if __name__ == "__main__":
    main()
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
    session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return session


def onnx_inference(
    session: ort.InferenceSession, input_tensor: np.ndarray
) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    result = session.run(["output_0"], {input_name: input_tensor})[0]
    if not isinstance(result, np.ndarray):
        raise TypeError("Expected ONNX model output_0 to be a NumPy array")
    return result


def create_inference_function(
    onnx_session: ort.InferenceSession,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap the ONNX session in the callable interface expected by MONAI inferers."""

    def onnx_inference_function(x: torch.Tensor) -> torch.Tensor:
        input_array = np.asarray(x)
        result_np = onnx_inference(onnx_session, input_array)
        result_torch = torch.Tensor(result_np)
        return result_torch

    return onnx_inference_function


def load_image(image_path: str) -> Nifti1Image:
    if not os.path.exists(image_path):
        raise ValueError(f"Image not found at {image_path}")
    nifti_image = cast(Nifti1Image, nib.load(image_path))

    return nifti_image


def convert_nifti_to_torch(nifti_image: Nifti1Image) -> torch.Tensor:
    """Load voxel data into a channel-first 5D tensor expected by the inferer."""

    torch_tensor = torch.Tensor(nifti_image.get_fdata())
    torch_tensor = torch_tensor.permute(2, 1, 0)
    torch_tensor = torch_tensor[None, None, :, :, :]
    return torch_tensor


def normalize_tensor(
    tensor: torch.Tensor, lower_perc: float = 0, upper_perc: float = 99.5
) -> torch.Tensor:
    """Scale intensities using percentile clipping to match model preprocessing."""

    lower_bound = torch.quantile(tensor, lower_perc / 100.0)
    upper_bound = torch.quantile(tensor, upper_perc / 100.0)
    normalized_tensor = (tensor - lower_bound) / (upper_bound - lower_bound)
    return normalized_tensor


def run_inference(
    onnx_session: ort.InferenceSession,
    input_image: torch.Tensor,
    patch_size: tuple[int, int, int] = (96, 96, 96),
) -> torch.Tensor:
    """Run sliding-window inference so large volumes can be processed patch by patch."""

    inferer = SlidingWindowInferer(
        roi_size=patch_size,
        sw_batch_size=1,
        overlap=0.5,
        mode="gaussian",
        sw_device="cpu",
        device="cpu",
        progress=True,
    )

    onnx_inference_function_1 = create_inference_function(onnx_session)
    output = inferer(inputs=input_image, network=onnx_inference_function_1)
    if not isinstance(output, torch.Tensor):
        raise TypeError("Expected sliding window inference to return a torch.Tensor")
    return output


def postprocess_output(output: torch.Tensor) -> np.ndarray:
    """Convert class logits into a uint8 segmentation mask in NIfTI axis order."""

    output_thresholded = output.squeeze(dim=0)
    output_thresholded = torch.argmax(output_thresholded, dim=0).int()
    output_thresholded = output_thresholded.permute(2, 1, 0)
    output_thresholded = output_thresholded.to(dtype=torch.uint8)
    output_thresholded = output_thresholded.numpy()
    return output_thresholded


def save_mask(mask: np.ndarray, affine: np.ndarray, output_path: str) -> None:
    result_image = nib.Nifti1Image(mask, affine)
    nib.save(result_image, output_path)


def main() -> None:
    args = parse_arguments()

    print("ONNX runtime is executed on:", ort.get_device())
    print("Loading ONNX model...")
    onnx_session = load_onnx_model(args.model_path)

    print("Loading input image...")
    nifti_image = load_image(args.image_path)
    image_tensor = convert_nifti_to_torch(nifti_image)
    normalized_image_tensor = normalize_tensor(image_tensor)

    print("Running inference...")
    model_output = run_inference(
        onnx_session, normalized_image_tensor, patch_size=args.patch_size
    )

    print("Running postprocessing and save image...")
    mask = postprocess_output(model_output)
    save_mask(mask, nifti_image.affine, args.output_path)
    print(f"Segmentation mask saved to {args.output_path}")


if __name__ == "__main__":
    main()
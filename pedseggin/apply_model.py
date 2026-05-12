import argparse
import ast
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from monai.data import NibabelWriter
from monai.inferers import SlidingWindowInferer
from monai.transforms import LoadImage


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for model inference."""

    parser = argparse.ArgumentParser(
        description="Generate segmentation mask using ONNX model"
    )
    parser.add_argument(
        "--image_path", type=Path, required=True, help="Path to the input image"
    )
    parser.add_argument(
        "--model_path", type=Path, required=True, help="Path to the ONNX model"
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("output_mask.nii"),
        help="Path to save the output mask",
    )
    parser.add_argument(
        "--patch_size",
        type=ast.literal_eval,
        default="(96, 96, 96)",
        help="Patch size to use for model inference",
    )
    return parser.parse_args()


def load_onnx_model(model_path: Path) -> ort.InferenceSession:
    """Create an ONNX Runtime session for the selected model file."""

    inference_session = ort.InferenceSession(
        str(model_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return inference_session


def run_onnx_inference(
    inference_session: ort.InferenceSession, input_tensor: np.ndarray
) -> np.ndarray:
    """Run a single ONNX forward pass for one input tensor batch."""

    model_input_name = inference_session.get_inputs()[0].name
    model_output = inference_session.run(
        ["output_0"], {model_input_name: input_tensor}
    )[0]
    if not isinstance(model_output, np.ndarray):
        raise TypeError("Expected ONNX model output_0 to be a NumPy array")
    return model_output


def create_monai_inference_adapter(
    inference_session: ort.InferenceSession,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Adapt the ONNX session to MONAI's callable inferer interface."""

    def monai_inference_adapter(input_patch: torch.Tensor) -> torch.Tensor:
        """Convert a MONAI patch tensor into ONNX inputs and outputs."""

        input_array = np.asarray(input_patch)
        output_array = run_onnx_inference(inference_session, input_array)
        output_tensor = torch.Tensor(output_array)
        return output_tensor

    return monai_inference_adapter


def load_image_from_disk(image_path: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load a NIfTI image from disk with MONAI and return model-ready tensor plus metadata."""

    if not image_path.exists():
        raise ValueError(f"Image not found at {image_path}")
    loaded_image, image_metadata = LoadImage(
        image_only=False,
        dtype=np.float32,
        ensure_channel_first=False,
    )(str(image_path))

    image_array = np.asarray(loaded_image, dtype=np.float32)
    volume_tensor = torch.from_numpy(image_array)
    volume_tensor = volume_tensor.permute(2, 1, 0)
    volume_tensor = volume_tensor[None, None, :, :, :]
    return volume_tensor, dict(image_metadata)


def normalize_intensity_tensor(
    image_tensor: torch.Tensor,
    lower_percentile: float = 0,
    upper_percentile: float = 99.5,
) -> torch.Tensor:
    """Scale intensities with percentile-based normalization."""

    #lower_bound = torch.quantile(image_tensor, lower_percentile / 100.0)
    #upper_bound = torch.quantile(image_tensor, upper_percentile / 100.0)

    lower_bound = torch.tensor(np.percentile(image_tensor.numpy(), lower_percentile))
    upper_bound = torch.tensor(np.percentile(image_tensor.numpy(), upper_percentile))
    
    normalized_tensor = (image_tensor - lower_bound) / (upper_bound - lower_bound)
    return normalized_tensor


def run_sliding_window_inference(
    inference_session: ort.InferenceSession,
    input_image_tensor: torch.Tensor,
    patch_size: tuple[int, int, int] = (96, 96, 96),
) -> torch.Tensor:
    """Run MONAI sliding-window inference over the full image volume."""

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
    """Convert model logits into a uint8 segmentation mask."""

    segmentation_mask = logits.squeeze(dim=0)
    segmentation_mask = torch.argmax(segmentation_mask, dim=0).int()
    segmentation_mask = segmentation_mask.permute(2, 1, 0)
    segmentation_mask = segmentation_mask.to(dtype=torch.uint8)
    segmentation_mask = segmentation_mask.numpy()
    return segmentation_mask


def save_segmentation_mask(
    segmentation_mask: np.ndarray,
    image_metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Write the segmentation mask to a NIfTI file on disk."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_writer = NibabelWriter(output_dtype=np.uint8)
    image_writer.set_data_array(segmentation_mask, channel_dim=None)
    image_writer.set_metadata(image_metadata, resample=False)
    image_writer.write(output_path, verbose=False)


def main() -> None:
    """Run the full CLI inference pipeline."""

    cli_arguments = parse_arguments()

    print("ONNX runtime is executed on:", ort.get_device())
    print("Loading ONNX model...")
    inference_session = load_onnx_model(Path(cli_arguments.model_path))

    print("Loading input image...")
    image_tensor, image_metadata = load_image_from_disk(Path(cli_arguments.image_path))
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
        image_metadata,
        Path(cli_arguments.output_path),
    )
    print(f"Segmentation mask saved to {cli_arguments.output_path}")


if __name__ == "__main__":
    main()

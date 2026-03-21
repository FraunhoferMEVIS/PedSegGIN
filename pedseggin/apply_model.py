import argparse
import ast
import os

import nibabel as nib
import numpy as np
import onnxruntime as ort
import torch
from monai.inferers import SlidingWindowInferer


def parse_arguments():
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


def load_onnx_model(model_path):
    session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return session


def onnx_inference(session, input_tensor):
    input_name = session.get_inputs()[0].name
    result = session.run(["output_0"], {input_name: input_tensor})
    return result


def create_inference_function(onnx_session):
    def onnx_inference_function(x):
        x = np.asarray(x)
        result_np = onnx_inference(onnx_session, x)
        result_np = result_np[0]
        result_torch = torch.Tensor(result_np)
        return result_torch

    return onnx_inference_function


def load_image(image_path):
    if not os.path.exists(image_path):
        raise ValueError(f"Image not found at {image_path}")
    nifti_image = nib.load(image_path)

    return nifti_image


def convert_nifti_to_torch(nifti_image):
    torch_tensor = torch.Tensor(nifti_image.get_fdata())
    torch_tensor = torch_tensor.permute(2, 1, 0)
    torch_tensor = torch_tensor[None, None, :, :, :]
    return torch_tensor


def normalize_tensor(tensor, lower_perc=0, upper_perc=99.5):
    lower_bound = torch.quantile(tensor, lower_perc / 100.0)
    upper_bound = torch.quantile(tensor, upper_perc / 100.0)
    normalized_tensor = (tensor - lower_bound) / (upper_bound - lower_bound)
    return normalized_tensor


def run_inference(onnx_session, input_image, patch_size=(96, 96, 96)):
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
    return output


def postprocess_output(output):
    output_thresholded = output.squeeze(dim=0)
    output_thresholded = torch.argmax(output_thresholded, dim=0).int()
    output_thresholded = output_thresholded.permute(2, 1, 0)
    output_thresholded = output_thresholded.to(dtype=torch.uint8)
    output_thresholded = output_thresholded.numpy()
    return output_thresholded


def save_mask(mask, affine, output_path):
    result_image = nib.Nifti1Image(mask, affine)
    nib.save(result_image, output_path)


def main():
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
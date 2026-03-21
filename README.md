# PedSegGIN

**Not for clinical use. Research use only.**

## Setting up with uv

Install `uv` first if it is not already available.

```
uv python install 3.13
uv sync
```

This creates a local virtual environment in `.venv` and installs the project in editable mode with its dependencies.

## Usage
You need the deep learning model in ONNX format and the input image in NIfTI format. The image has to be resampled to a voxel size of 1.5 x 1.5 x 1.5 mm^3. The script will take care of intensity normalization. The output is an integer label encoded mask in NIfTI format.

```
uv run python -m pedseggin.apply_model --image_path <path_to_image> --model_path <path_to_model> --output_path <output_file_name>
```

After installation, you can also use the console command:

```
uv run pedseggin --image_path <path_to_image> --model_path <path_to_model> --output_path <output_file_name>
```

## Trained Models
Trained models to be used with this script can be found in the folder `models`. They are tracked using git lfs and can be added as normal files. `.gitattributes` is configured to automatically track all `.onnx` models with git lfs.

We offer the following models:

* **pediatric_ct_1p5mm_96x96x96.onnx** Trained on Pediatric-CT-SEG (TCIA dataset). Images were resampled to a voxel size of 1.5^3 mm^3 with a patch size of 96^3 during training.
* **pediatric_ct_1p5mm_96x96x96_gin.onnx** Trained on Pediatric-CT-SEG (TCIA dataset) using GIN augmentation. Images were resampled to a voxel size of 1.5^3 mm^3 with a patch size of 96^3 during training.
* **totalsegmentator_v2_1p5mm_96x96x96_gin.onnx** Trained on TotalSegmentatorV2 CT data using GIN augmentation. Images were resampled to a voxel size of 1.5^3 mm^3 with a patch size of 96^3 during training.

## Running Tests

Install the development dependencies and run the end-to-end test suite with coverage:

```
uv sync --group dev
uv run pytest
```

The pytest configuration reports terminal coverage for `pedseggin` and also writes `coverage.xml` for CI integration.

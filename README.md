# monai-onnx-nnunet-inference

**Not for clinical use, use for research only.**

## Setting up conda environment
```
conda create -n monaionnxinference python=3.11
conda activate monaionnxinference
python -m pip install -r requirements.txt
```

## Usage
You need your deep learning model in ONNX format and the input image, which has to be correctly resampled, but can be unnormalized, in Nifti format. The script outputs a integer label encoded mask in Nifti format.

```
python apply_model.py --image_path <path_to_image> --model_path <path_to_model> --output_path <output_file_name>
```

## Trained Models
Trained models to be used with this script can be found in the folder `models`. They are tracked using git lfs and can be added as normal files. `.gitattributes` is configured to automatically track all `.onnx` models with git lfs.

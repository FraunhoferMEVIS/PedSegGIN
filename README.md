# PedSegGIN

**Not for clinical use. Research use only.**

## Setting up conda environment
```
conda create -n pedseggin python=3.13
conda activate pedseggin
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Usage
You need the deep learning model in ONNX format and the input image in NIfTI format. The image has to be resampled to a voxel size of 1.5 x 1.5 x 1.5 mm^3, but the script will take care of intensity normalization. The output is an integer label encoded mask in NIfTI format.

```
python -m pedseggin.apply_model --image_path <path_to_image> --model_path <path_to_model> --output_path <output_file_name>
```

After installation, you can also use the console command:

```
pedseggin --image_path <path_to_image> --model_path <path_to_model> --output_path <output_file_name>
```

## Trained Models
Trained models to be used with this script can be found in the folder `models`. They are tracked using git lfs and can be added as normal files. `.gitattributes` is configured to automatically track all `.onnx` models with git lfs.

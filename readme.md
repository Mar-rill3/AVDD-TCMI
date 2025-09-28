# AVDD-TCMI

## TCM Feature Extraction
We provide a script that automatically extracts Traditional Chinese Medicine (TCM) facial features from all videos within a specified directory.

You can run the script `feature_extraction/get_face_area.py` to extract it. 

## Model

We provide the training script for our model along with the pre-trained model itself. The model’s parameters have been meticulously tuned and optimized for our specific dataset, allowing it to be executed directly without further configuration. For users intending to adapt this model to a different dataset, please refer to the `model/Model.py` file and modify the sections marked with `TODO` comments, which are designated for dataset migration and customization.

## Usage

1 Download Provided Dataset Features.(https://huggingface.co/datasets/Mar-rill/AVDD-TCMI-dataset)

2 Update the `model/dataset_conf.json` file to point to the path of the downloaded dataset.

3 Run the script `model/train.py` to train.

3 Run the script `model/test.py` to test.

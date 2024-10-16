# Cloud Mask Prediction and Cloud-Free Image Generation

This repository contains code and notebooks related to the **Cloud Mask Prediction** task, part of a supervised learning assignment to detect clouds in Sentinel-2 satellite imagery. The goal of the project is to predict cloud-covered pixels and generate cloud-free images.

![compare_Jan](https://gitlab.ethz.ch/image-based-mapping-hs2024/group3/-/raw/main/Assignment1/plots/compare_Jan.png)


<div align="center">
  <img src="https://gitlab.ethz.ch/image-based-mapping-hs2024/group3/-/raw/main/Assignment1/plots/cloud_free.jpg" alt="Cloud Free Image" width="500"/>
</div>


## Project Structure

```
├── data/
│   ├── pixel_type/               # Contains .npz files with pixel type classification (used for training)
│   │   ├── pixel_type_train1.npz
│   │   ├── pixel_type_train2.npz
│   │   └── pixel_type_train3.npz
│   ├── train_csv/                # Merged CSVs with training data
│   │   ├── merged_train1.csv
│   │   ├── merged_train2.csv
│   │   └── merged_train3.csv
│   ├── valid_area_mask/          # Valid area masks (HDF5 format) for each Sentinel-2 image
│   │   ├── test_S2_valid_area.h5
│   │   ├── train1_S2_valid_area.h5
│   │   ├── train2_S2_valid_area.h5
│   │   └── train3_S2_valid_area.h5
│   └── .gitkeep
├── other/
│   ├── data_explorer.ipynb       # Exploratory analysis on the dataset
│   ├── morphological_experiments_masks.ipynb # Experimenting with masks using morphological operations
│   └── .gitkeep
├── result/
│   ├── model/                    # Trained models saved as joblib files
│   │   ├── rf_best_with_neighbor.joblib     # Model trained with neighbor features
│   │   ├── rf_best_without_neighbor.joblib  # Model trained without neighbor features
│   ├── predict_cloud_mask/        # Predicted cloud masks for test data
│   │   ├── test_predict_baseline.h5
│   │   ├── test_predict_neighbor.h5
│   └── .gitkeep
├── util/                         
│   ├── evaluation.py             # Evaluation metrics and methods
│   ├── features.py               # Feature extraction methods (including neighborhood stats)
│   ├── tools.py                  # Helper functions and utilities for data processing
│   ├── visualization.py          # Code for visualizing results, cloud masks, etc.
│   └── .gitkeep
├── cloudfree_generation.ipynb     # Generates cloud-free images from predictions
├── data_check.ipynb               # Ensures data consistency after normalization
├── data_process.py                # Normalizes and processes image data
├── evaluation.ipynb               # Evaluates the model's performance on the test data
├── generate_training_sets.py      # Generates training data and extracts relevant features
├── params.yaml                    # Configuration file for hyperparameters and model settings
├── predict.ipynb                  # Makes predictions on test data using the trained model
├── requirements.txt               # Lists dependencies for the project
├── select_valid_area.ipynb        # Selects valid regions and classifies each pixel
├── train.ipynb                    # Trains the model and optimizes hyperparameters
```

## Detailed Description of Files

- **data_process.py**:
  - This script calculates statistical properties of each band and performs global normalization to standardize the images. The resulting images are compressed into `uint8` format to reduce memory usage.
- **data_check.ipynb**:
  - This notebook ensures that the dimensions of the images remain consistent after normalization and that the data values stay within the expected range of [0, 255].
- **select_valid_area.ipynb**:
  - This notebook identifies the valid area of each image, creates a boolean mask for the valid region, and classifies each pixel into different types based on its category.
- **generate_training_sets.py**:
  - Responsible for generating the training data points and extracting relevant features from the images for training the model.
- **train.ipynb**:
  - This notebook covers splitting the dataset into training and validation sets, training the model, and performing hyperparameter optimization.
- **predict.ipynb**:
  - Runs predictions on the test set using the trained model, which classifies pixels into cloud and background classes.
- **evaluation.ipynb**:
  - Evaluates the model performance on the test dataset, providing metrics such as precision, recall, and F1-score.
- **cloudfree_generation.ipynb**:
  - Generates cloud-free images by using the trained model to remove cloud pixels from the test data.

## Setup and Installation

1. Install the required dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Adjust any parameters in `params.yaml` as needed.

## Running the Code

- **Data Preprocessing**:
  - To normalize the data and check its integrity, first run:
- **Training the Model**:
  - Use the `train.ipynb` notebook to train your model and optimize hyperparameters.
- **Prediction and Evaluation**:
  - After training, use `predict.ipynb` to classify cloud pixels in the test set. The model's performance can be evaluated using `evaluation.ipynb`.
- **Cloud-Free Image Generation**:
  - Run `cloudfree_generation.ipynb` to generate cloud-free versions of the satellite images.

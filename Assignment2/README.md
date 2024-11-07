# Canopy Height Regression with Sentinel-1 and Sentinel-2 Data

This repository contains code and resources for a deep learning project focused on canopy height regression using Sentinel-1 SAR and Sentinel-2 RGBNIR imagery. The goal is to leverage multi-modal satellite data for accurate prediction of forest canopy heights.

![Unet_baseline_with_SAR_results_compare](https://gitlab.ethz.ch/image-based-mapping-hs2024/group3/-/blob/main/Assignment2/result/Unet/baseline_with_SAR/Unet_baseline_with_SAR_results_compare.png)

## Project Structure

```
graphqlCopy code├── data/
│   ├── data_download_link.txt     # Instructions for downloading the dataset
├── result/
│   ├── CNN/                       # Results for CNN experiments
│   ├── Unet/                      # Results for baseline UNet experiments
│   ├── Unet_paper/                # Results for UNet model experiments based on research papers
├── util/
│   ├── eval.py                    # Evaluation metrics (e.g., MSE, R2) for regression tasks
│   ├── tool.py                    # Utility functions (e.g., seeding, statistical calculations)
│   ├── visualization.py           # Visualization utilities for model predictions and error maps
├── dataexplore.ipynb              # Data exploration and visualization notebook
├── dataset.py                     # Dataset class for handling patch extraction and normalization
├── hyperparameter_tuning.py       # Script for hyperparameter tuning using random search
├── model.py                       # Definition of Unet and CNN architectures
├── predict.py                     # Script for running inference on test data and saving predictions
├── preprocess.py                  # Preprocessing and interpolation of missing values (e.g., filling NaNs)
├── SAR_stat.txt                   # Pre-calculated mean and std values for SAR channels (VV, VH)
├── train.py                       # Training loop and model checkpointing
```

## Detailed Description of Files

- **dataset.py**:
  - Defines the `SentinelDataset` class, which extracts patches of specified size and stride from the input images. The class supports additional features such as NDVI, polarization ratio, and row/column information for easier handling in data loaders.
- **hyperparameter_tuning.py**:
  - Implements a random search for hyperparameter tuning, exploring the optimal combination of patch size, learning rate, L2 regularization, and loss function for improved model performance.
- **model.py**:
  - Contains the implementations of `baselineUNet` and `ImprovedUNet`. The improved model includes additional features such as spatial or channel attention and residual connections to enhance model capacity.
- **preprocess.py**:
  - Preprocesses SAR and RGBNIR data by filling NaN values using interpolation techniques and normalizing the data. This step ensures clean inputs for training and evaluation.
- **train.py**:
  - The main training script that loads the data, applies data augmentation, and trains the model with a specified loss function and optimizer. Includes saving the best and final model checkpoints.
- **predict.py**:
  - Runs predictions on a test dataset using the trained model and saves the results for visualization and evaluation.
- **util/visualization.py**:
  - Provides functions for visualizing results, including 2D error histograms, ground truth, predictions, and error maps.
- **util/eval.py**:
  - Defines evaluation metrics (e.g., MSE, MAE, R2) for assessing the model's performance on the regression task.

## Setup and Installation

1. Install the required dependencies:

   ```
   bash
   
   
   Copy code
   pip install -r requirements.txt
   ```

2. Update the dataset paths in `data/` and any necessary configuration files as needed.

## Running the Project

1. **Preprocess the Data**:
   - Run `preprocess.py` to clean and normalize the SAR and RGBNIR images.
2. **Train the Model**:
   - Use `train.py` to train the UNet or Improved UNet models. Hyperparameters can be adjusted in the script, or `hyperparameter_tuning.py` can be used for random search.
3. **Make Predictions**:
   - After training, use `predict.py` to generate tree height predictions for the test set.
4. **Evaluate and Visualize**:
   - Use the evaluation functions in `util/eval.py` and visualization functions in `util/visualization.py` to assess model performance and visualize predictions.

## Hyperparameter Tuning

- The hyperparameter search space includes:
  - **Patch Size**: [64, 128]
  - **L2 Regularization**: [0.001, 0.01, 0.1]
  - **Learning Rate**: [0.001, 0.01]
  - **Loss Function**: [Huber Loss, MAE, MSE]

For each combination, the model is trained for a limited number of epochs to find the best-performing set of parameters.
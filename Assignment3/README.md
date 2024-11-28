# Assignment 3:  Dynamic World Multi-class Classification

This project focuses on multi-task semantic segmentation applied to remote sensing imagery using several encoder-decoder-based models. The tasks include land cover classification (DynamicWorld labels) and analysis of the hydrological changes in the research area.

![compare_Jan](Assignment3/plots/dataexplore/test/Dec/test_Dec.png)

## Project Structure

### File Organization

```
Assignment3
├── dataexplore/         # Exploratory analysis scripts and notebooks
├── results/             # Training results including models, metrics, and plots
│   ├── DeepSegNet/      # Results for the DeepSegNetMultiTask model
│   │   ├── metrics/     # Metrics analysis
│   │   ├── plots/       # Loss curves and other visualizations
│   │   ├── DeepSegNet_predicted_DW.h5     # Predicted DynamicWorld labels
│   │   ├── DeepSegNet_predicted_CLOUD.h5  # Predicted cloud masks
│   │   ├── loss_curve.png                 # Training loss curve
│   │   └── IBM_Assignment3_DeepSegNet_best.pth  # Best model weights
│   ├── SegNet/          # Results for the SegNetMultiTask model
│   │   ├── metrics/
│   │   ├── plots/
│   │   ├── SegNet_predicted_DW.h5         # Predicted DynamicWorld labels
│   │   ├── SegNet_predicted_CLOUD.h5      # Predicted cloud masks
│   │   ├── loss_curve.png                 # Training loss curve
│   │   └── IBM_Assignment3_SegNet_best.pth  # Best model weights
│   └── config.json      # Configuration file for experiments
├── util/                # Utility functions and helper scripts
│   ├── dw_type.py       # DynamicWorld label definitions
│   ├── eval.py          # Evaluation metrics and functions
│   ├── tools.py         # Miscellaneous helper functions
│   ├── visualization.py # Visualization utilities
│   └── .gitkeep
├── dataset.py           # Dataset class definitions
├── evaluate.py          # Script for evaluating the models
├── generate_invalid_index.py # Preprocessing to generate invalid indices
├── model.py             # Model architectures including SegNet and DeepSegNet
├── params.yaml          # Hyperparameters and configurations
├── predict.py           # Prediction script
├── requirements.txt     # Required dependencies
├── preprocess.py        # Data preprocessing pipeline
├── train.py             # Model training script
└── water_level.py       # Optional analysis for water dynamics
```

------

## Detailed Description of Files

### 1. Models

- **SegNetMultiTask**: A multi-task version of SegNet designed for land cover classification and cloud detection.
- **DeepSegNetMultiTask**: An improved version with deeper architecture and skip connections for better multi-scale feature learning.
- **Unet**: This Unet model was referred from the paper (González-Vélez et al., 2022) for LULC classification.

### 2. Scripts

- `train.py`: Trains the models on the preprocessed dataset.
- `evaluate.py`: Evaluates the models and generates metrics such as precision, recall, and F1-score.
- `predict.py`: Produces predictions for test data.
- `preprocess.py`: Prepares the data for training by handling invalid indices and creating patches.

------

### 3. Results

All model outputs, including predicted labels, metrics, and visualizations, are saved under the `results` directory.

## Setup and Installation

1. Install the required dependencies:

   ```plaintext
   pip install -r requirements.txt
   ```

   

2. Update the dataset paths in `data/` and any necessary configuration files as needed.
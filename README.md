# SunflowerDehullingEfficiency

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-FF6F00?logo=pytorch)](https://github.com/pytorch/pytorch/releases/tag/v2.6.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository provides the source code of the Deep Learning model used in the manuscript "Genetic dissection of dehulling efficiency in sunflower". Here, we trained and evaluated a Convolutional Neural Networks to predict the dehulling efficiency based on RGB images.
## Results on the Test Set

| Metric                  | Value |
|-------------------------|-------|
| F1-Score                | 0.37  |
| Acc. with tolerance = 1 | 0.84  |
| MAE                     | 0.80  |
| Cohen's Quadratic Kappa | 0.84  |

 ## Installation Instructions
1. Clone this project
```
git clone git@github.com:grimmlab/SunflowerDehullingEfficiency.git
```
2. Install requirements
```
cd SunflowerDehullingEfficiency
pip install -r requirements.txt
```
3. Download the folder with the dataset split files (`splits`) from Mendeley Data (doi.org/10.17632/27d9gfczt3.1) and paste it in `SunflowerDehullingEfficiency/data`.
4. Download image patches (`patches.zip`) from Mendeley Data and paste the unzipped folder in `SunflowerDehullingEfficiency/data`.
5. Download the folder with the model file (`models.zip`) from Mendeley Data and paste the unzipped folder in `SunflowerDehullingEfficiency`.
6. Run inference on the test set. This step will print the results to the console.
```
python3 run_inference.py
```

## Reproducibility
Hyperparameters can be optimized using the following command. Change the file according to your use-case.
```
python3 optimize_hyperparameter_focal_loss.py
```
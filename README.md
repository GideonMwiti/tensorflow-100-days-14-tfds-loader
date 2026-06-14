# tensorflow-100-days-14-tfds-loader

This repository demonstrates how to load, inspect, preprocess, and train models on datasets from the TensorFlow Datasets (`tfds`) catalog. It is Project 14 of a 100-day TensorFlow coding challenge.

## Description
TensorFlow Datasets is a collection of public datasets ready-to-use with TensorFlow. It handles downloading and caching the raw data, converting it into `tf.data.Dataset` format.

In this project:
1. **Catalog Loading**: Loads the MNIST dataset dynamically via `tfds.load` with split configurations and dataset metadata.
2. **Metadata Inspection**: Programmatically prints dataset properties such as description, splits, total samples count, features shape, and class labels.
3. **Pipeline Preprocessing**: Maps normalized pixel scaling (`/ 255.0`), setups caching, shuffling, and optimized prefetching.
4. **Model Training**: Trains a fully connected Multilayer Perceptron (MLP) directly on the TFDS-loaded train pipeline and evaluates accuracy using the test pipeline.

## How to Run
1. Ensure dependencies are installed:
   ```bash
   pip install tensorflow tensorflow-datasets matplotlib numpy
   ```
2. Execute the dataset loader and training run:
   ```bash
   python main.py
   ```

## Results and Visualizations
Running the script generates `tfds_loader_results.png` showing:
- **Training Loss Curve**: The training and validation loss decay curves over 3 epochs.
- **Sample Predictions Gallery**: Extracted samples from the preprocessed TFDS test pipeline displaying predicted vs. actual digits with color-coded verification labels (green for correct, red for incorrect).

![TFDS Results](tfds_loader_results.png)

## Tags
`tensorflow2` `tensorflow-datasets` `tfds` `data-loading` `keras` `mlp` `image-preprocessing` `100-days-of-code` `python`

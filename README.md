# Cats vs Dogs Image Classification using SVM

## Objective
Train a Support Vector Machine (SVM) to classify images of cats and dogs using the Kaggle Dogs vs Cats dataset.

## Dataset Used
Microsoft Cats and Dogs Dataset

This dataset contains labeled images of cats and dogs and was used to train and evaluate an SVM classifier for binary image classification.

## Kaggle Dataset Information
Dataset: Dogs vs Cats (Kaggle competition)
URL: https://www.kaggle.com/competitions/dogs-vs-cats/data

Download the dataset from Kaggle and place at least 500 cat images in `dataset/cats` and 500 dog images in `dataset/dogs`.

## Data Preprocessing
- Images are loaded with OpenCV (`cv2`).
- Each image is resized to 64x64.
- Images are converted to RGB for plotting.
- Images are flattened into 1D feature vectors for the SVM.
- Labels: Cat = 0, Dog = 1
- Dataset is split into training and testing sets (80/20), stratified by class.

## SVM Algorithm Explanation
We use scikit-learn's `SVC` (Support Vector Classifier) with a linear kernel. Features are scaled using `StandardScaler` before training.

## Training Procedure
- Load 500 cat and 500 dog images (skip corrupted files).
- Resize and flatten images to feature vectors.
- Split data into train/test sets.
- Fit `StandardScaler` on training features and transform both train and test sets.
- Train `SVC(kernel='linear')` on scaled training features.

## Evaluation Metrics
- Accuracy score
- Confusion matrix
- Classification report (precision, recall, f1-score)

## Results
The script prints the number of training and testing images, the accuracy, and the classification report. It also saves two images under the `images/` folder:
- `confusion_matrix.png`
- `sample_predictions.png`

## Future Improvements
- Use more data and data augmentation.
- Try different kernels or other classifiers (Random Forest, CNN).
- Use feature reduction (PCA) to speed up training.

## Instructions to Run
1. Ensure Python 3.8+ is installed.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare dataset folders:
- Place at least 500 cat images in `dataset/cats`.
- Place at least 500 dog images in `dataset/dogs`.

4. Run the script:

```bash
python svm_cat_dog_classifier.py
```

The script will create an `images/` folder if it does not exist and save the visualizations there.

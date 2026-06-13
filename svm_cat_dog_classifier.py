import os
import glob
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_images_from_folder(folder_path, label, limit):
    images = []
    features = []
    labels = []
    paths = glob.glob(os.path.join(folder_path, '*'))
    random.shuffle(paths)
    count = 0
    for p in paths:
        if count >= limit:
            break
        try:
            img = cv2.imread(p)
            if img is None:
                # skip corrupted or unreadable files
                print(f"Skipping unreadable image: {p}")
                continue
            # resize to 64x64
            img_resized = cv2.resize(img, (64, 64))
            # convert BGR to RGB for plotting
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            # flatten image to feature vector
            feat = img_rgb.flatten()
            images.append(img_rgb)
            features.append(feat)
            labels.append(label)
            count += 1
        except Exception as e:
            print(f"Error processing {p}: {e}")
            continue

    return features, labels, images


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_confusion_matrix(cm, out_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_sample_predictions(images, y_true, y_pred, out_path, ncols=4, nrows=4):
    total = ncols * nrows
    if len(images) < total:
        total = len(images)
        nrows = max(1, total // ncols)
    plt.figure(figsize=(ncols * 3, nrows * 3))
    for i in range(total):
        plt.subplot(nrows, ncols, i + 1)
        plt.imshow(images[i])
        plt.axis('off')
        true_label = 'Dog' if y_true[i] == 1 else 'Cat'
        pred_label = 'Dog' if y_pred[i] == 1 else 'Cat'
        plt.title(f"T:{true_label} P:{pred_label}")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    random.seed(42)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_cats = os.path.join(base_dir, 'dataset', 'cats')
    dataset_dogs = os.path.join(base_dir, 'dataset', 'dogs')
    images_out = os.path.join(base_dir, 'images')
    ensure_dir(images_out)

    # check dataset folders
    if not os.path.isdir(dataset_cats) or not os.path.isdir(dataset_dogs):
        print('Dataset folders missing. Please place cat images in "dataset/cats" and dog images in "dataset/dogs".')
        print('Download the Kaggle Dogs vs Cats dataset and extract files into these folders.')
        return

    # required number per class
    required_per_class = 500

    # load images
    print('Loading cat images...')
    cat_feats, cat_labels, cat_images = load_images_from_folder(dataset_cats, 0, required_per_class)
    print('Loading dog images...')
    dog_feats, dog_labels, dog_images = load_images_from_folder(dataset_dogs, 1, required_per_class)

    if len(cat_feats) < required_per_class or len(dog_feats) < required_per_class:
        print(f'Not enough images. Need at least {required_per_class} cats and {required_per_class} dogs after skipping corrupted files.')
        print(f'Found cats: {len(cat_feats)}, dogs: {len(dog_feats)}')
        return

    # combine
    X = np.array(cat_feats + dog_feats)
    y = np.array(cat_labels + dog_labels)
    imgs = np.array(cat_images + dog_images)

    # split into train and test (keep corresponding images)
    X_train, X_test, y_train, y_test, imgs_train, imgs_test = train_test_split(
        X, y, imgs, test_size=0.2, stratify=y, random_state=42
    )

    print(f'Number of training images: {len(X_train)}')
    print(f'Number of testing images: {len(X_test)}')

    # scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # train SVM
    print('Training SVM classifier...')
    clf = SVC(kernel='linear', random_state=42)
    clf.fit(X_train_scaled, y_train)

    # predict
    y_pred = clf.predict(X_test_scaled)

    # evaluation
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Cat', 'Dog'])

    print(f'Accuracy: {acc:.4f}')
    print('Classification Report:')
    print(report)

    # save visualizations
    cm_path = os.path.join(images_out, 'confusion_matrix.png')
    sp_path = os.path.join(images_out, 'sample_predictions.png')
    save_confusion_matrix(cm, cm_path)

    # prepare sample predictions (take first 16)
    save_sample_predictions(imgs_test, y_test, y_pred, sp_path)

    print(f'Confusion matrix saved to {cm_path}')
    print(f'Sample predictions saved to {sp_path}')


if __name__ == '__main__':
    main()

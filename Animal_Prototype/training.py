import cv2
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from skimage.feature import hog
import joblib

def extract_hog(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img = cv2.resize(img, (256, 256))  # standard size
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Extract HOG descriptor (shape feature)
    features, _ = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                      cells_per_block=(2, 2), block_norm='L2-Hys', 
                      visualize=True)
    
    return features

features = []
labels = []

healthy_path = r"C:\Users\sushm\Desktop\HARI\Sem 3\MOC lab\Animal_Prototype\augmented\augmented\healthy"
injured_path = r"C:\Users\sushm\Desktop\HARI\Sem 3\MOC lab\Animal_Prototype\augmented\augmented\injured"

print("📌 Extracting CAT shape features...")

for img in os.listdir(healthy_path):
    f = extract_hog(os.path.join(healthy_path, img))
    if f is not None:
        features.append(f)
        labels.append(0)   # healthy

for img in os.listdir(injured_path):
    f = extract_hog(os.path.join(injured_path, img))
    if f is not None:
        features.append(f)
        labels.append(1)   # injured

features = np.array(features)
labels = np.array(labels)

print(" Samples Loaded:", len(features))

# PCA
n_components = min(len(features), 50)
pca = PCA(n_components=n_components)
reduced = pca.fit_transform(features)

print(" Training SVM...")
svm = SVC(kernel='rbf', probability=True)
svm.fit(reduced, labels)

joblib.dump(pca, "cat_health_pca.model")
joblib.dump(svm, "cat_health_svm.model")

print("TRAINING DONE — Models Saved Successfully!")

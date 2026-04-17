import cv2
import joblib
import numpy as np
from skimage.feature import hog

# Load models
pca = joblib.load("cat_health_pca.model")
svm = joblib.load("cat_health_svm.model")

def extract_hog(img):
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features, _ = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                      cells_per_block=(2, 2), block_norm='L2-Hys',
                      visualize=True)
    return features

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    features = extract_hog(frame).reshape(1, -1)
    reduced = pca.transform(features)
    prediction = svm.predict(reduced)[0]

    label = "Healthy" if prediction == 0 else "Injured"
    color = (0,255,0) if prediction == 0 else (0,0,255)

    cv2.putText(frame, label, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.imshow("Animal Health Detection (SVM + OpenCV)", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

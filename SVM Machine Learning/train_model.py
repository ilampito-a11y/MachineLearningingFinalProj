
import numpy as np
import joblib
import csv
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# SETTINGS
# ==========================================

PROCESSED_PATH = Path("processed")
MODEL_PATH = Path("models")

# Create models folder
MODEL_PATH.mkdir(exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

print("LOADING DATASET...")

X = np.load(PROCESSED_PATH / "X_mfcc.npy")
y = np.load(PROCESSED_PATH / "y_labels.npy")

# Convert alphabet string into 26 individual letters
letters = np.array(
    list(np.load(PROCESSED_PATH / "label_names.npy").item())
)
class_ids = np.arange(len(letters)) 
print("Features shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of letters:", len(letters))

# ==========================================
# SPLIT TRAINING AND TESTING DATA
# ==========================================

print("\nSPLITTING DATASET...")

sample_indices = np.arange(len(y))

(
    X_train, X_test,
    y_train, y_test,
    train_indices, test_indices
) = train_test_split(
    X,
    y,
    sample_indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# CREATE SVM MODEL
# ==========================================

print("\nCREATING SVM MODEL...")

model = Pipeline([
    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")

# ==========================================
# TEST MODEL
# ==========================================

print("\nEVALUATING MODEL...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predictions,
    labels=class_ids,
    target_names=letters.tolist(),
    zero_division=0
))

# ==========================================
# CONFUSION MATRIX
# ==========================================

print("GENERATING CONFUSION MATRIX...")

display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=class_ids,
    display_labels=letters,
    xticks_rotation=90
)

plt.title("Voice Recognition - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    MODEL_PATH / "confusion_matrix.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# SAVE MODEL
# ==========================================

print("\nSAVING TRAINED MODEL...")

joblib.dump(
    model,
    MODEL_PATH / "voice_letter_svm.joblib"
)

# ==========================================
# SAVE TEST PREDICTIONS
# ==========================================

metadata_path = PROCESSED_PATH / "recording_labels.csv"

with open(metadata_path, newline="") as file:
    metadata = list(csv.DictReader(file))

if len(metadata) != len(y):
    raise ValueError("Recording metadata does not match dataset.")

with open(
    MODEL_PATH / "test_predictions.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Recording",
        "Actual Letter",
        "Predicted Letter",
        "Correct"
    ])

    for i, predicted in enumerate(predictions):

        index = test_indices[i]

        actual_letter = letters[int(y_test[i])]
        predicted_letter = letters[int(predicted)]

        writer.writerow([
            metadata[index]["Recording"],
            actual_letter,
            predicted_letter,
            actual_letter == predicted_letter
        ])

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n================================")
print("MACHINE LEARNING TRAINING FINISHED")
print("================================")

print(f"Final Accuracy: {accuracy * 100:.2f}%")

print("\nSaved files:")
print("models/voice_letter_svm.joblib")
print("models/confusion_matrix.png")
print("models/test_predictions.csv")

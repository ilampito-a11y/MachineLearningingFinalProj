
import librosa
import numpy as np
import string
import csv

from pathlib import Path
from collections import Counter

# ==========================================
# SETTINGS
# ==========================================

SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160

DATASET_PATH = Path("dataset")
OUTPUT_PATH = Path("processed")

ALPHABET = string.ascii_uppercase


# ==========================================
# EXTRACT MFCC FEATURES
# ==========================================

def extract_mfcc(file_path):

    # Load audio file
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Check for empty or silent recordings
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-4:
        raise ValueError("Recording is empty or silent")

    # Remove leading and trailing silence
    audio, _ = librosa.effects.trim(audio, top_db=30)

    if len(audio) < int(0.08 * SAMPLE_RATE):
        raise ValueError("Recording is too short")

    # Calculate MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Calculate changes in MFCC coefficients (delta)
    if mfcc.shape[1] >= 5:
        delta = librosa.feature.delta(
            mfcc,
            width=5,
            mode="nearest"
        )
    else:
        delta = np.zeros_like(mfcc)

    # Calculate statistical features
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    delta_mean = np.mean(delta, axis=1)
    delta_std = np.std(delta, axis=1)

    # Combine all features into one vector
    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        delta_mean,
        delta_std
    ])

    return features.astype(np.float32)


# ==========================================
# PROCESS ENTIRE DATASET
# ==========================================

def main():

    X = []
    y = []

    file_information = []

    OUTPUT_PATH.mkdir(exist_ok=True)

    print("STARTING MFCC FEATURE EXTRACTION")
    print("--------------------------------")

    # Loop through letters A-Z
    for letter_number, letter in enumerate(ALPHABET):

        letter_folder = DATASET_PATH / letter

        recordings = sorted(letter_folder.glob("*.wav"))

        print(f"\nProcessing letter {letter}...")

        if not recordings:
            print("WARNING: No recordings found!")
            continue

        successful = 0

        # Process every recording in the folder
        for recording in recordings:

            try:

                features = extract_mfcc(recording)

                X.append(features)
                y.append(letter_number)

                file_information.append([
                    recording.name,
                    letter,
                    letter_number
                ])

                successful += 1

            except Exception as error:

                print(f"Skipping {recording.name}: {error}")

        print(f"Successfully processed: {successful}")

    # ======================================
    # SAVE PROCESSED DATA
    # ======================================

    if not X:
        print("ERROR: No audio recordings were processed.")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    np.save(OUTPUT_PATH / "X_mfcc.npy", X)
    np.save(OUTPUT_PATH / "y_labels.npy", y)

    np.save(
        OUTPUT_PATH / "label_names.npy",
        np.array(ALPHABET)
    )

    # Save information about each recording
    with open(
        OUTPUT_PATH / "recording_labels.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Recording",
            "Letter",
            "Numerical_Label"
        ])

        writer.writerows(file_information)

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n--------------------------------")
    print("FEATURE EXTRACTION COMPLETED")
    print("--------------------------------")

    print("Feature matrix shape:", X.shape)
    print("Label matrix shape:", y.shape)

    print("\nRecordings per letter:")

    counts = Counter(y)

    for number, letter in enumerate(ALPHABET):

        print(f"{letter}: {counts[number]}")

    print("\nFiles saved in the processed folder:")
    print("X_mfcc.npy")
    print("y_labels.npy")
    print("label_names.npy")
    print("recording_labels.csv")


if __name__ == "__main__":
    main()

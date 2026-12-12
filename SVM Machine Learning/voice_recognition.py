
import sounddevice as sd
import numpy as np
import librosa
import joblib
import string
import time
import wave

from pathlib import Path
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ==========================================
# SETTINGS
# ==========================================

SAMPLE_RATE = 16000
RECORD_SECONDS = 2

N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_DIR / "dataset"
PROCESSED_PATH = PROJECT_DIR / "processed"
MODEL_PATH = PROJECT_DIR / "models"
FEEDBACK_PATH = PROJECT_DIR / "feedback_dataset"

MODEL_PATH.mkdir(exist_ok=True)

# Alphabet dictionary
letter_to_number = {
    letter: number
    for number, letter in enumerate(string.ascii_uppercase)
}

number_to_letter = {
    number: letter
    for letter, number in letter_to_number.items()
}


# ==========================================
# LOAD ORIGINAL DATASET
# ==========================================

print("LOADING ORIGINAL DATASET...")

X = np.load(PROCESSED_PATH / "X_mfcc.npy")
y = np.load(PROCESSED_PATH / "y_labels.npy")

# ==========================================
# VERIFY DATASET ACCESS
# ==========================================

print("\n====================================")
print("DATASET VERIFICATION")
print("====================================")

print("Project directory:", PROJECT_DIR)

print("\nChecking original WAV recordings...")

total_recordings = 0

for letter in string.ascii_uppercase:

    folder = DATASET_PATH / letter

    if folder.exists():

        recordings = list(folder.glob("*.wav"))

        count = len(recordings)

    else:

        count = 0

    total_recordings += count

    print(f"{letter}: {count} recordings")

print("\nTotal original WAV recordings:", total_recordings)

# Check processed data
print("\nChecking processed dataset...")

print("Feature matrix:", X.shape)
print("Label matrix:", y.shape)

# Count examples for each numerical class
counts = np.bincount(y, minlength=26)

print("\nPROCESSED LABEL DISTRIBUTION:")

for number, letter in enumerate(string.ascii_uppercase):

    print(f"{letter} (Label {number}): {counts[number]}")

print("\nTotal processed recordings:", len(y))

# Verify all classes exist
missing_letters = [
    string.ascii_uppercase[i]
    for i in range(26)
    if counts[i] == 0
]

if missing_letters:

    print("\nWARNING: Missing letters:", missing_letters)

else:

    print("\nSUCCESS: All 26 letters are present!")

print("\n====================================")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)

if X.ndim != 2 or X.shape[1] != 52:
    raise ValueError("Expected 52 MFCC features.")

if len(X) != len(y):
    raise ValueError("Feature and label counts do not match.")


# ==========================================
# EXTRACT MFCC FEATURES
# ==========================================

def extract_mfcc(audio):

    audio = np.asarray(
        audio,
        dtype=np.float32
    ).reshape(-1)

    if audio.size == 0 or np.max(np.abs(audio)) < 1e-4:
        raise ValueError("Recording is silent.")

    audio, _ = librosa.effects.trim(
        audio,
        top_db=30
    )

    if len(audio) < int(0.08 * SAMPLE_RATE):
        raise ValueError("Recording is too short.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    if mfcc.shape[1] >= 5:

        delta = librosa.feature.delta(
            mfcc,
            width=5,
            mode="nearest"
        )

    else:
        delta = np.zeros_like(mfcc)

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    delta_mean = np.mean(delta, axis=1)
    delta_std = np.std(delta, axis=1)

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        delta_mean,
        delta_std
    ])

    return features.reshape(1, -1)


# ==========================================
# LOAD PREVIOUS FEEDBACK
# ==========================================

def load_feedback():

    global X, y

    feedback_count = 0

    for letter in string.ascii_uppercase:

        folder = FEEDBACK_PATH / letter

        if not folder.exists():
            continue

        for recording in folder.glob("*.wav"):

            try:

                audio, sr = librosa.load(
                    recording,
                    sr=SAMPLE_RATE,
                    mono=True
                )

                features = extract_mfcc(audio)

                X = np.vstack([X, features])

                y = np.append(
                    y,
                    letter_to_number[letter]
                )

                feedback_count += 1

            except Exception as error:

                print(
                    f"Could not load {recording}: {error}"
                )

    print("Previous feedback recordings:", feedback_count)
    print("Total training samples:", len(X))


# ==========================================
# TRAIN / RETRAIN MODEL
# ==========================================

def train_model():

    global model

    print("\nTRAINING UPDATED SVM MODEL...")

    model = Pipeline([

        ("scaler", StandardScaler()),

        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))

    ])

    model.fit(X, y)

    # Save updated model
    joblib.dump(
        model,
        MODEL_PATH / "voice_letter_svm.joblib"
    )

    print("MODEL UPDATED SUCCESSFULLY!")

    print("Training samples:", len(X))


# ==========================================
# RECORD AUDIO
# ==========================================

def record_voice():

    print("\nGet ready...")

    time.sleep(1)

    print("RECORDING - SAY YOUR LETTER!")

    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    audio = audio.flatten()

    # Microphone diagnostics
    peak = float(np.max(np.abs(audio)))

    rms = float(
        np.sqrt(np.mean(audio ** 2))
    )

    print(f"Microphone peak: {peak:.4f}")
    print(f"Microphone RMS: {rms:.4f}")

    if peak < 0.005:
        print("WARNING: Very quiet recording.")

    if peak > 0.98:
        print("WARNING: Recording may be clipping.")

    return audio


# ==========================================
# SAVE VERIFIED AUDIO
# ==========================================

def save_feedback(audio, correct_letter):

    folder = FEEDBACK_PATH / correct_letter

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = folder / (
        f"{correct_letter}_{timestamp}.wav"
    )

    # Convert microphone audio to 16-bit WAV
    audio_int16 = (
        np.clip(audio, -1.0, 1.0) * 32767
    ).astype(np.int16)

    with wave.open(str(filename), "wb") as wav:

        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)

        wav.writeframes(
            audio_int16.tobytes()
        )

    print("Saved feedback:", filename)


# ==========================================
# SESSION REWARD SYSTEM
# ==========================================

session_correct = 0
session_total = 0
reward_score = 0


def display_score():

    print("\n========== REWARD SCORE ==========")

    print("Correct predictions:", session_correct)
    print("Total verified predictions:", session_total)

    print("Reward points:", reward_score)

    if session_total > 0:

        accuracy = (
            session_correct / session_total
        ) * 100

        print(f"Session accuracy: {accuracy:.2f}%")

    print("==================================")


# ==========================================
# RECOGNIZE AND LEARN
# ==========================================

def recognize_letter():

    global X, y
    global session_correct, session_total
    global reward_score

    try:

        # Record voice
        audio = record_voice()

        # Extract MFCC features
        features = extract_mfcc(audio)

        print("\nAnalyzing your voice...")

        # Predict letter
        prediction = model.predict(features)

        predicted_number = int(prediction[0])

        predicted_letter = number_to_letter[
            predicted_number
        ]

        print("\n================================")
        print("VOICE RECOGNITION RESULTS")
        print("================================")

        print("Predicted letter:", predicted_letter)
        print("Numerical value:", predicted_number)

        print("================================")

        # Ask user for feedback
        feedback = input(
            "\nWas the prediction correct? "
            "(Y = Yes, N = No, S = Skip): "
        ).strip().upper()

        if feedback == "S":

            print("Feedback skipped.")
            return

        elif feedback == "Y":

            correct_letter = predicted_letter

            session_correct += 1
            session_total += 1
            reward_score += 1

            print("\n+1 REWARD POINT!")
            print("Correct prediction confirmed.")

        elif feedback == "N":

            actual_letter = input(
                "What letter did you actually say? "
                "(A-Z): "
            ).strip().upper()

            if actual_letter not in letter_to_number:

                print("Invalid letter. Feedback skipped.")
                return

            correct_letter = actual_letter

            session_total += 1
            reward_score -= 1

            print("\n-1 REWARD POINT!")
            print("Correct answer:", correct_letter)

        else:

            print("Invalid response. Try again.")
            return

        # Save audio using VERIFIED label
        save_feedback(
            audio,
            correct_letter
        )

        # Extract verified features
        new_features = extract_mfcc(audio)

        # Add new training example
        X = np.vstack([
            X,
            new_features
        ])

        y = np.append(
            y,
            letter_to_number[correct_letter]
        )

        # Retrain SVM using all accumulated examples
        train_model()

        print("\nNEW EXAMPLE LEARNED!")
        print(
            "Actual letter:",
            correct_letter
        )

        display_score()

    except Exception as error:

        print("\nRecognition error:", error)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    global model

    print("\n====================================")
    print("PERSONAL VOICE LEARNING SYSTEM")
    print("====================================")

    # Show selected microphone
    try:

        microphone = sd.query_devices(kind="input")

        print("Microphone:", microphone["name"])

    except Exception as error:

        print("Could not identify microphone:", error)

    # Load previous corrections
    load_feedback()

    # Initial training using original data + feedback
    train_model()

    print("\nSYSTEM READY!")

    while True:

        print("\nPress ENTER to speak.")
        print("Type Q to quit.")

        command = input("Command: ").strip().upper()

        if command == "Q":

            print("\nClosing system...")
            display_score()

            print("Total training examples:", len(X))

            break

        recognize_letter()


if __name__ == "__main__":
    main()


import sounddevice as sd
import numpy as np
import string
import wave
import time
from pathlib import Path

# -----------------------------
# SETTINGS
# -----------------------------

SAMPLE_RATE = 16000
RECORD_SECONDS = 2
RECORDINGS_PER_LETTER = 10

DATASET_FOLDER = Path("dataset")

# -----------------------------
# RECORDING FUNCTION
# -----------------------------

def record_letter(letter, recording_number):

    print(f"\nGet ready to say the letter {letter}.")

    input("Press ENTER when ready to record...")

    time.sleep(1)

    print("Recording... SAY THE LETTER NOW!")

    # Record audio from microphone
    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    # Convert recording into a NumPy array
    audio = np.asarray(audio, dtype=np.int16).reshape(-1)

    # Create folder for this letter
    letter_folder = DATASET_FOLDER / letter
    letter_folder.mkdir(parents=True, exist_ok=True)

    # Name the recording
    filename = letter_folder / f"{letter}_{recording_number:03d}.wav"

    # Save recording as WAV file
    with wave.open(str(filename), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio.tobytes())

    print(f"Saved: {filename}")


# -----------------------------
# MAIN PROGRAM
# -----------------------------

def main():

    alphabet = string.ascii_uppercase

    print("VOICE RECOGNITION DATASET CREATION")
    print("-----------------------------------")
    print("You will record each letter of the alphabet.")
    print("Say the letter name clearly when recording.")
    print("Type Q at any recording prompt to stop.")

    for letter in alphabet:

        letter_folder = DATASET_FOLDER / letter
        letter_folder.mkdir(parents=True, exist_ok=True)

        # Count existing recordings so we can resume later
        existing = len(list(letter_folder.glob("*.wav")))

        print(f"\n========== LETTER {letter} ==========")

        for i in range(RECORDINGS_PER_LETTER):

            try:
                record_letter(letter, existing + i + 1)

            except KeyboardInterrupt:
                print("\nRecording stopped.")
                return

    print("\nALL RECORDINGS COMPLETED!")
    print("Your dataset is saved in the dataset folder.")


if __name__ == "__main__":
    main()

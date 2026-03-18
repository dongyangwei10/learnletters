"""Test the ONNX model against training data samples.

Loads audio from training/data/{A..Z}/, extracts MFCC features,
runs inference with the ONNX model, and reports classification accuracy.
"""

import glob
import os
import random

import librosa
import numpy as np
import onnxruntime as ort

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SR = 16000
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 400
N_MELS = 40
N_FRAMES = 40

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "letter_cnn.onnx")

SEED = 42
random.seed(SEED)


def extract_mfcc(wav_path):
    """Extract MFCC features from a wav file, matching training pipeline."""
    y, _ = librosa.load(wav_path, sr=SR)
    y = librosa.util.fix_length(y, size=SR)

    mfcc = librosa.feature.mfcc(
        y=y, sr=SR, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
    )
    mfcc = mfcc.T[:N_FRAMES, :]  # (40, 13)

    if mfcc.shape[0] < N_FRAMES:
        pad = np.zeros((N_FRAMES - mfcc.shape[0], N_MFCC))
        mfcc = np.vstack([mfcc, pad])

    return mfcc.astype(np.float32)


def load_test_samples(num_per_letter=5):
    """Select a subset of samples per letter for testing."""
    samples = []
    for i, letter in enumerate(LETTERS):
        letter_dir = os.path.join(DATA_DIR, letter)
        if not os.path.isdir(letter_dir):
            print(f"Warning: missing directory for {letter}")
            continue
        wavs = sorted(glob.glob(os.path.join(letter_dir, "*.wav")))
        selected = random.sample(wavs, min(num_per_letter, len(wavs)))
        for wav in selected:
            samples.append((wav, i, letter))
    return samples


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return

    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name

    samples = load_test_samples(num_per_letter=5)
    print(f"Testing {len(samples)} samples across {len(LETTERS)} letters\n")

    correct = 0
    total = 0
    per_letter_correct = {letter: 0 for letter in LETTERS}
    per_letter_total = {letter: 0 for letter in LETTERS}
    misclassified = []

    for wav_path, label_idx, letter in samples:
        mfcc = extract_mfcc(wav_path)
        input_tensor = mfcc[np.newaxis, np.newaxis, :, :]  # (1, 1, 40, 13)

        outputs = session.run(None, {input_name: input_tensor})
        logits = outputs[0][0]
        predicted_idx = int(np.argmax(logits))
        predicted_letter = LETTERS[predicted_idx]

        per_letter_total[letter] += 1
        total += 1

        if predicted_idx == label_idx:
            correct += 1
            per_letter_correct[letter] += 1
        else:
            misclassified.append((os.path.basename(wav_path), letter, predicted_letter))

    # Overall accuracy
    accuracy = correct / total * 100 if total > 0 else 0
    print(f"Overall accuracy: {correct}/{total} ({accuracy:.1f}%)\n")

    # Per-letter accuracy
    print("Per-letter accuracy:")
    for letter in LETTERS:
        t = per_letter_total[letter]
        c = per_letter_correct[letter]
        acc = c / t * 100 if t > 0 else 0
        status = "OK" if c == t else "FAIL"
        print(f"  {letter}: {c}/{t} ({acc:.0f}%) {status}")

    # Misclassifications
    if misclassified:
        print(f"\nMisclassified samples ({len(misclassified)}):")
        for filename, expected, predicted in misclassified:
            print(f"  {filename}: expected={expected}, predicted={predicted}")
    else:
        print("\nNo misclassifications!")


if __name__ == "__main__":
    main()

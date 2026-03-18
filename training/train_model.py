"""Train a small CNN to classify English letter pronunciations, then export to ONNX.

Reads WAV files from training/data/{A..Z}/, extracts MFCC features,
trains a lightweight CNN (~5,600 params), and exports to model/letter_cnn.onnx.
"""

import glob
import os
import random

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SR = 16000
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 400
N_MELS = 40
N_FRAMES = 40  # first 40 frames of MFCC

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")


class LetterDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples  # list of (wav_path, label_index)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        y, _ = librosa.load(path, sr=SR)
        y = librosa.util.fix_length(y, size=SR)  # pad/trim to 1 second

        mfcc = librosa.feature.mfcc(
            y=y, sr=SR, n_mfcc=N_MFCC,
            n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        # mfcc shape: (13, ~41), transpose and take first N_FRAMES
        mfcc = mfcc.T[:N_FRAMES, :]  # (40, 13)

        # Pad if fewer than N_FRAMES
        if mfcc.shape[0] < N_FRAMES:
            pad = np.zeros((N_FRAMES - mfcc.shape[0], N_MFCC))
            mfcc = np.vstack([mfcc, pad])

        tensor = torch.FloatTensor(mfcc).unsqueeze(0)  # (1, 40, 13)
        return tensor, label


class LetterCNN(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3),     # (1,40,13) -> (16,38,11)
            nn.ReLU(),
            nn.MaxPool2d(2),                      # -> (16,19,5)
            nn.Conv2d(16, 32, kernel_size=3),    # -> (32,17,3)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),        # -> (32,1,1)
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def load_samples():
    """Load all wav file paths and labels."""
    samples = []
    for i, letter in enumerate(LETTERS):
        letter_dir = os.path.join(DATA_DIR, letter)
        if not os.path.isdir(letter_dir):
            print(f"Warning: missing directory for {letter}")
            continue
        wavs = sorted(glob.glob(os.path.join(letter_dir, "*.wav")))
        for wav in wavs:
            samples.append((wav, i))
    return samples


def train():
    all_samples = load_samples()
    print(f"Total samples: {len(all_samples)}")

    # Shuffle and split 80/20
    random.shuffle(all_samples)
    split = int(len(all_samples) * 0.8)
    train_samples = all_samples[:split]
    val_samples = all_samples[split:]
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_ds = LetterDataset(train_samples)
    val_ds = LetterDataset(val_samples)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = LetterCNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(100):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()
            train_total += labels.size(0)

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)

        train_acc = train_correct / train_total * 100
        val_acc = val_correct / val_total * 100

        if (epoch + 1) % 10 == 0 or val_acc > best_val_acc:
            print(
                f"Epoch {epoch + 1:3d}: "
                f"train_loss={train_loss / train_total:.4f} "
                f"train_acc={train_acc:.1f}% "
                f"val_acc={val_acc:.1f}%"
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    print(f"\nBest validation accuracy: {best_val_acc:.1f}%")

    # Load best model
    model.load_state_dict(best_state)
    model.eval()

    # Export to ONNX
    os.makedirs(MODEL_DIR, exist_ok=True)
    onnx_path = os.path.join(MODEL_DIR, "letter_cnn.onnx")

    dummy_input = torch.randn(1, 1, N_FRAMES, N_MFCC)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    file_size = os.path.getsize(onnx_path)
    print(f"ONNX model saved to {onnx_path} ({file_size} bytes)")


if __name__ == "__main__":
    train()

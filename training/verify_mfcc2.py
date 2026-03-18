"""Compare JS-style mel filterbank with librosa's, and find MFCC diff."""

import numpy as np
import librosa
from scipy.fftpack import dct

SR = 16000
N_FFT = 512
HOP_LENGTH = 400
N_MELS = 40
N_MFCC = 13
N_FRAMES = 40

# Build JS-style mel filterbank
def build_js_filterbank():
    n_bins = N_FFT // 2 + 1
    mel_min = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + (SR / 2.0) / 700.0)
    mel_points = np.array([mel_min + i * (mel_max - mel_min) / (N_MELS + 1)
                           for i in range(N_MELS + 2)])
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bin_freqs = np.arange(n_bins) * SR / N_FFT

    fb = np.zeros((N_MELS, n_bins))
    for m in range(N_MELS):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]
        for k in range(n_bins):
            freq = bin_freqs[k]
            if freq >= f_left and freq <= f_center and f_center > f_left:
                fb[m, k] = (freq - f_left) / (f_center - f_left)
            elif freq > f_center and freq <= f_right and f_right > f_center:
                fb[m, k] = (f_right - freq) / (f_right - f_center)
        enorm = 2.0 / (f_right - f_left)
        fb[m] *= enorm
    return fb

js_fb = build_js_filterbank()
librosa_fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, norm='slaney')

print("=== Mel filterbank comparison ===")
print(f"JS fb shape:      {js_fb.shape}")
print(f"librosa fb shape: {librosa_fb.shape}")
max_diff = np.abs(js_fb - librosa_fb).max()
mean_diff = np.abs(js_fb - librosa_fb).mean()
print(f"Max diff:  {max_diff:.10f}")
print(f"Mean diff: {mean_diff:.10f}")

# Show where the biggest differences are
if max_diff > 1e-8:
    idx = np.unravel_index(np.abs(js_fb - librosa_fb).argmax(), js_fb.shape)
    print(f"Max diff at mel={idx[0]}, bin={idx[1]}")
    print(f"  JS:      {js_fb[idx[0], idx[1]]:.10f}")
    print(f"  librosa: {librosa_fb[idx[0], idx[1]]:.10f}")

    # Check nonzero patterns
    js_nnz = (js_fb > 0).sum(axis=1)
    lib_nnz = (librosa_fb > 0).sum(axis=1)
    nnz_diff = np.where(js_nnz != lib_nnz)[0]
    if len(nnz_diff) > 0:
        print(f"\nFilters with different number of nonzero bins: {nnz_diff}")
        for m in nnz_diff[:5]:
            print(f"  mel {m}: JS has {js_nnz[m]} nonzero, librosa has {lib_nnz[m]} nonzero")

# Now compute full MFCC using JS filterbank and compare
wav_path = "data/A/sample_001.wav"
y, _ = librosa.load(wav_path, sr=SR)
y = librosa.util.fix_length(y, size=SR)

# librosa MFCC
mfcc_librosa = librosa.feature.mfcc(
    y=y, sr=SR, n_mfcc=N_MFCC,
    n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
).T[:N_FRAMES, :]

# JS-equivalent MFCC using JS filterbank
from scipy.signal import get_window
window = get_window('hann', N_FFT, fftbins=True)
pad_len = N_FFT // 2
y_padded = np.pad(y, pad_len, mode='constant')
num_frames = min(N_FRAMES, (len(y_padded) - N_FFT) // HOP_LENGTH + 1)

all_mel_db = np.zeros((num_frames, N_MELS))
for frame in range(num_frames):
    offset = frame * HOP_LENGTH
    segment = y_padded[offset:offset + N_FFT] * window
    fft_result = np.fft.fft(segment, N_FFT)
    n_bins = N_FFT // 2 + 1
    power = np.abs(fft_result[:n_bins]) ** 2
    mel_energies = js_fb @ power  # Using JS filterbank
    mel_db = 10.0 * np.log10(np.maximum(mel_energies, 1e-10))
    all_mel_db[frame] = mel_db

g_max = all_mel_db.max()
all_mel_db = np.maximum(all_mel_db, g_max - 80.0)
mfcc_js_fb = dct(all_mel_db, type=2, axis=1, norm='ortho')[:, :N_MFCC]

print(f"\n=== MFCC with JS filterbank vs librosa ===")
max_diff2 = np.abs(mfcc_js_fb - mfcc_librosa[:num_frames]).max()
mean_diff2 = np.abs(mfcc_js_fb - mfcc_librosa[:num_frames]).mean()
print(f"Max diff:  {max_diff2:.6f}")
print(f"Mean diff: {mean_diff2:.6f}")

# Also check: what does the model predict with librosa MFCC vs JS MFCC?
import torch
import sys
sys.path.insert(0, '.')
from train_model import LetterCNN

model_path = "../model/letter_cnn.onnx"
import onnxruntime as ort

session = ort.InferenceSession(model_path)

def predict_onnx(mfcc_2d):
    """mfcc_2d: (40, 13)"""
    inp = mfcc_2d.astype(np.float32).reshape(1, 1, N_FRAMES, N_MFCC)
    outputs = session.run(None, {"input": inp})
    logits = outputs[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    idx = probs.argmax()
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[idx], probs[idx]

letter1, conf1 = predict_onnx(mfcc_librosa)
letter2, conf2 = predict_onnx(mfcc_js_fb)
print(f"\nPrediction with librosa MFCC: {letter1} ({conf1*100:.1f}%)")
print(f"Prediction with JS-fb MFCC:  {letter2} ({conf2*100:.1f}%)")

# Test multiple samples
print(f"\n=== Test predictions across letters ===")
for test_letter in "ABCFXZ":
    wav = f"data/{test_letter}/sample_001.wav"
    y2, _ = librosa.load(wav, sr=SR)
    y2 = librosa.util.fix_length(y2, size=SR)
    mfcc2 = librosa.feature.mfcc(
        y=y2, sr=SR, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    ).T[:N_FRAMES, :]
    pred, conf = predict_onnx(mfcc2)
    print(f"  {test_letter} -> predicted {pred} ({conf*100:.1f}%)")

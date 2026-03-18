"""Verify JS-style filterbank (with librosa default mel scale) matches librosa."""

import numpy as np
import librosa
from scipy.fftpack import dct
from scipy.signal import get_window

SR = 16000
N_FFT = 512
HOP_LENGTH = 400
N_MELS = 40
N_MFCC = 13
N_FRAMES = 40

# JS-equivalent mel scale (librosa default, htk=False)
F_SP = 200.0 / 3.0
MIN_LOG_HZ = 1000.0
MIN_LOG_MEL = MIN_LOG_HZ / F_SP  # 15.0
LOG_STEP = np.log(6.4) / 27.0

def hz_to_mel_js(hz):
    if hz < MIN_LOG_HZ:
        return hz / F_SP
    return MIN_LOG_MEL + np.log(hz / MIN_LOG_HZ) / LOG_STEP

def mel_to_hz_js(mel):
    if mel < MIN_LOG_MEL:
        return mel * F_SP
    return MIN_LOG_HZ * np.exp((mel - MIN_LOG_MEL) * LOG_STEP)

def build_js_filterbank():
    n_bins = N_FFT // 2 + 1
    mel_min = hz_to_mel_js(0.0)
    mel_max = hz_to_mel_js(SR / 2.0)
    mel_points = [mel_min + i * (mel_max - mel_min) / (N_MELS + 1)
                  for i in range(N_MELS + 2)]
    hz_points = [mel_to_hz_js(m) for m in mel_points]
    bin_freqs = np.arange(n_bins) * SR / N_FFT

    fb = np.zeros((N_MELS, n_bins))
    for m in range(N_MELS):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]
        fdiff_lower = f_center - f_left
        fdiff_upper = f_right - f_center
        for k in range(n_bins):
            freq = bin_freqs[k]
            lower = (freq - f_left) / fdiff_lower if fdiff_lower > 0 else 0
            upper = (f_right - freq) / fdiff_upper if fdiff_upper > 0 else 0
            fb[m, k] = max(0, min(lower, upper))
        enorm = 2.0 / (f_right - f_left)
        fb[m] *= enorm
    return fb

js_fb = build_js_filterbank()
librosa_fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, norm='slaney')

print("=== Mel filterbank comparison ===")
max_diff = np.abs(js_fb - librosa_fb).max()
mean_diff = np.abs(js_fb - librosa_fb).mean()
print(f"Max diff:  {max_diff:.12f}")
print(f"Mean diff: {mean_diff:.12f}")

js_nnz = (js_fb > 0).sum(axis=1)
lib_nnz = (librosa_fb > 0).sum(axis=1)
nnz_diff = np.where(js_nnz != lib_nnz)[0]
if len(nnz_diff) > 0:
    print(f"Filters with different nonzero bins: {nnz_diff}")
else:
    print("All filters have same number of nonzero bins!")

# Full MFCC comparison
wav_path = "data/A/sample_001.wav"
y, _ = librosa.load(wav_path, sr=SR)
y = librosa.util.fix_length(y, size=SR)

mfcc_librosa = librosa.feature.mfcc(
    y=y, sr=SR, n_mfcc=N_MFCC,
    n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
).T[:N_FRAMES, :]

# JS-equivalent MFCC using new JS filterbank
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
    mel_energies = js_fb @ power
    mel_db = 10.0 * np.log10(np.maximum(mel_energies, 1e-10))
    all_mel_db[frame] = mel_db

g_max = all_mel_db.max()
all_mel_db = np.maximum(all_mel_db, g_max - 80.0)
mfcc_js = dct(all_mel_db, type=2, axis=1, norm='ortho')[:, :N_MFCC]

print(f"\n=== MFCC comparison ===")
max_diff2 = np.abs(mfcc_js - mfcc_librosa[:num_frames]).max()
mean_diff2 = np.abs(mfcc_js - mfcc_librosa[:num_frames]).mean()
print(f"Max diff:  {max_diff2:.6f}")
print(f"Mean diff: {mean_diff2:.6f}")

if max_diff2 < 0.1:
    print("MFCC matches librosa!")
else:
    print(f"MFCC still mismatched!")

# Test predictions on multiple letters
print(f"\n=== Model predictions (librosa MFCC) ===")
import torch
import sys
sys.path.insert(0, '.')
from train_model import LetterCNN

model = LetterCNN()
state = torch.load("../model/letter_cnn.onnx".replace(".onnx", ".pt"),
                   map_location="cpu", weights_only=True) if False else None

# Use ONNX if available, otherwise use PyTorch
try:
    import onnxruntime as ort
    session = ort.InferenceSession("../model/letter_cnn.onnx")
    def predict(mfcc_2d):
        inp = mfcc_2d.astype(np.float32).reshape(1, 1, N_FRAMES, N_MFCC)
        logits = session.run(None, {"input": inp})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        idx = probs.argmax()
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[idx], probs[idx]
except ImportError:
    # Use PyTorch directly
    best_state = torch.load("../model/letter_cnn_best.pt", map_location="cpu", weights_only=True) \
        if os.path.exists("../model/letter_cnn_best.pt") else None
    model = LetterCNN()
    def predict(mfcc_2d):
        inp = torch.FloatTensor(mfcc_2d).reshape(1, 1, N_FRAMES, N_MFCC)
        with torch.no_grad():
            logits = model(inp)[0].numpy()
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        idx = probs.argmax()
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[idx], probs[idx]

for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    wav = f"data/{letter}/sample_001.wav"
    y2, _ = librosa.load(wav, sr=SR)
    y2 = librosa.util.fix_length(y2, size=SR)

    # librosa MFCC
    mfcc_lib = librosa.feature.mfcc(
        y=y2, sr=SR, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    ).T[:N_FRAMES, :]

    # JS-equiv MFCC
    y2_pad = np.pad(y2, pad_len, mode='constant')
    nf = min(N_FRAMES, (len(y2_pad) - N_FFT) // HOP_LENGTH + 1)
    mel_db2 = np.zeros((nf, N_MELS))
    for f in range(nf):
        off = f * HOP_LENGTH
        seg = y2_pad[off:off + N_FFT] * window
        fft_r = np.fft.fft(seg, N_FFT)
        pw = np.abs(fft_r[:n_bins]) ** 2
        me = js_fb @ pw
        mel_db2[f] = 10.0 * np.log10(np.maximum(me, 1e-10))
    gm = mel_db2.max()
    mel_db2 = np.maximum(mel_db2, gm - 80.0)
    mfcc_j = dct(mel_db2, type=2, axis=1, norm='ortho')[:, :N_MFCC]
    # pad to N_FRAMES
    if nf < N_FRAMES:
        mfcc_j = np.vstack([mfcc_j, np.zeros((N_FRAMES - nf, N_MFCC))])

    pred_lib, conf_lib = predict(mfcc_lib)
    pred_js, conf_js = predict(mfcc_j)
    match_lib = "✓" if pred_lib == letter else "✗"
    match_js = "✓" if pred_js == letter else "✗"
    print(f"  {letter}: librosa→{pred_lib}({conf_lib*100:.0f}%){match_lib}  js→{pred_js}({conf_js*100:.0f}%){match_js}")

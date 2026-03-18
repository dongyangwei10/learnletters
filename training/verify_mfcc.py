"""Compare MFCC computed by librosa vs JS-equivalent algorithm to find mismatches."""

import numpy as np
import librosa

SR = 16000
N_FFT = 512
HOP_LENGTH = 400
N_MELS = 40
N_MFCC = 13
N_FRAMES = 40

wav_path = "data/A/sample_001.wav"
y, _ = librosa.load(wav_path, sr=SR)
y = librosa.util.fix_length(y, size=SR)  # 1 second

# ── librosa MFCC (same as training) ──
mfcc_librosa = librosa.feature.mfcc(
    y=y, sr=SR, n_mfcc=N_MFCC,
    n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
)
mfcc_librosa = mfcc_librosa.T[:N_FRAMES, :]  # (40, 13)

# ── JS-equivalent MFCC step by step ──

# Step 0: Check librosa's internal behavior
# librosa.stft uses center=True by default. Check pad_mode default.
import inspect
stft_sig = inspect.signature(librosa.stft)
print("librosa.stft defaults:")
for name, param in stft_sig.parameters.items():
    if param.default is not inspect.Parameter.empty:
        print(f"  {name} = {param.default}")

# Also check melspectrogram
mel_sig = inspect.signature(librosa.feature.melspectrogram)
print("\nlibrosa.feature.melspectrogram defaults:")
for name, param in mel_sig.parameters.items():
    if param.default is not inspect.Parameter.empty:
        print(f"  {name} = {param.default}")

print(f"\nlibrosa version: {librosa.__version__}")

# Step 1: Center-pad (matching librosa center=True)
pad_len = N_FFT // 2
# Need to check: does librosa use 'constant' or 'reflect' by default?
# Let's try both
stft_defaults = {p.name: p.default for p in stft_sig.parameters.values()
                 if p.default is not inspect.Parameter.empty}
pad_mode = stft_defaults.get('pad_mode', 'constant')
print(f"\nUsing pad_mode='{pad_mode}' (from librosa default)")

if pad_mode == 'constant':
    y_padded = np.pad(y, pad_len, mode='constant')
elif pad_mode == 'reflect':
    y_padded = np.pad(y, pad_len, mode='reflect')
else:
    y_padded = np.pad(y, pad_len, mode='constant')

# Step 2: STFT with Hann window (periodic)
from scipy.signal import get_window
window = get_window('hann', N_FFT, fftbins=True)

num_frames = min(N_FRAMES, (len(y_padded) - N_FFT) // HOP_LENGTH + 1)
print(f"num_frames = {num_frames}")
print(f"librosa mfcc shape = {mfcc_librosa.shape}")

# Compute power spectrum frame by frame
mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, norm='slaney')
print(f"\nMel filterbank shape: {mel_basis.shape}")
print(f"Mel filterbank range: [{mel_basis.min():.6f}, {mel_basis.max():.6f}]")

# Compare mel filterbank with JS version
# JS builds triangular filters with Slaney norm = 2/(f_right - f_left)
# librosa also does this with norm='slaney'

all_mel_db_js = np.zeros((num_frames, N_MELS))

for frame in range(num_frames):
    offset = frame * HOP_LENGTH
    segment = y_padded[offset:offset + N_FFT] * window

    # FFT
    fft_result = np.fft.fft(segment, N_FFT)
    n_bins = N_FFT // 2 + 1

    # Power spectrum
    power = np.abs(fft_result[:n_bins]) ** 2

    # Mel energies
    mel_energies = mel_basis @ power

    # Convert to dB (JS version: 10 * log10(max(x, 1e-10)))
    mel_db = 10.0 * np.log10(np.maximum(mel_energies, 1e-10))
    all_mel_db_js[frame] = mel_db

# Apply top_db=80 clipping
global_max = all_mel_db_js.max()
db_floor = global_max - 80.0
all_mel_db_js = np.maximum(all_mel_db_js, db_floor)

# Now compare with librosa's internal mel spectrogram
mel_spec_librosa = librosa.feature.melspectrogram(
    y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
)
mel_db_librosa = librosa.power_to_db(mel_spec_librosa, ref=1.0)
mel_db_librosa_frames = mel_db_librosa.T[:N_FRAMES, :]

print(f"\n=== Mel dB comparison (frame 0) ===")
print(f"JS-equiv mel dB[0,:5]:     {all_mel_db_js[0, :5]}")
print(f"librosa mel dB[0,:5]:      {mel_db_librosa_frames[0, :5]}")
print(f"Diff[0,:5]:                {all_mel_db_js[0, :5] - mel_db_librosa_frames[0, :5]}")

print(f"\n=== Mel dB ranges ===")
print(f"JS-equiv: [{all_mel_db_js.min():.2f}, {all_mel_db_js.max():.2f}]")
print(f"librosa:  [{mel_db_librosa_frames.min():.2f}, {mel_db_librosa_frames.max():.2f}]")

# DCT (JS-equivalent with ortho norm)
from scipy.fftpack import dct
mfcc_js = dct(all_mel_db_js, type=2, axis=1, norm='ortho')[:, :N_MFCC]

print(f"\n=== MFCC comparison (frame 0) ===")
print(f"JS-equiv MFCC[0]:  {mfcc_js[0]}")
print(f"librosa MFCC[0]:   {mfcc_librosa[0]}")
print(f"Diff[0]:           {mfcc_js[0] - mfcc_librosa[0]}")

print(f"\n=== MFCC comparison (frame 5) ===")
print(f"JS-equiv MFCC[5]:  {mfcc_js[5]}")
print(f"librosa MFCC[5]:   {mfcc_librosa[5]}")
print(f"Diff[5]:           {mfcc_js[5] - mfcc_librosa[5]}")

max_diff = np.abs(mfcc_js - mfcc_librosa[:num_frames]).max()
mean_diff = np.abs(mfcc_js - mfcc_librosa[:num_frames]).mean()
print(f"\n=== Overall MFCC difference ===")
print(f"Max absolute diff:  {max_diff:.6f}")
print(f"Mean absolute diff: {mean_diff:.6f}")

if max_diff < 0.1:
    print("\n✓ MFCC computation matches librosa closely!")
else:
    print(f"\n✗ MFCC mismatch detected (max diff = {max_diff:.2f})")
    print("  Investigating per-step differences...")

    # Check if mel filterbank matches
    # Build JS-style filterbank
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_bins = N_FFT // 2 + 1
    mel_min = hz_to_mel(0.0)
    mel_max = hz_to_mel(SR / 2.0)
    mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_points = mel_to_hz(mel_points)
    bin_freqs = np.arange(n_bins) * SR / N_FFT

    js_filterbank = np.zeros((N_MELS, n_bins))
    for m in range(N_MELS):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]
        for k in range(n_bins):
            freq = bin_freqs[k]
            if freq >= f_left and freq <= f_center and f_center > f_left:
                js_filterbank[m, k] = (freq - f_left) / (f_center - f_left)
            elif freq > f_center and freq <= f_right and f_right > f_center:
                js_filterbank[m, k] = (f_right - freq) / (f_right - f_center)
        # Slaney norm
        enorm = 2.0 / (f_right - f_left)
        js_filterbank[m] *= enorm

    fb_diff = np.abs(js_filterbank - mel_basis).max()
    print(f"\n  Mel filterbank max diff: {fb_diff:.8f}")

    # Check if the issue is center padding mode
    # Try with reflect padding
    y_reflect = np.pad(y, pad_len, mode='reflect')
    all_mel_db_reflect = np.zeros((num_frames, N_MELS))
    for frame in range(num_frames):
        offset = frame * HOP_LENGTH
        segment = y_reflect[offset:offset + N_FFT] * window
        fft_result = np.fft.fft(segment, N_FFT)
        power = np.abs(fft_result[:n_bins]) ** 2
        mel_energies = mel_basis @ power
        mel_db = 10.0 * np.log10(np.maximum(mel_energies, 1e-10))
        all_mel_db_reflect[frame] = mel_db
    g_max = all_mel_db_reflect.max()
    all_mel_db_reflect = np.maximum(all_mel_db_reflect, g_max - 80.0)
    mfcc_reflect = dct(all_mel_db_reflect, type=2, axis=1, norm='ortho')[:, :N_MFCC]

    diff_const = np.abs(mfcc_js - mfcc_librosa[:num_frames]).mean()
    diff_reflect = np.abs(mfcc_reflect - mfcc_librosa[:num_frames]).mean()
    print(f"\n  Mean diff with constant pad: {diff_const:.4f}")
    print(f"  Mean diff with reflect pad:  {diff_reflect:.4f}")
    if diff_reflect < diff_const:
        print("  → librosa uses reflect padding!")
    else:
        print("  → constant padding is closer (or padding isn't the issue)")

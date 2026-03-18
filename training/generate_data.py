"""Generate training data for letter pronunciation classifier.

Uses torchaudio Tacotron2 TTS to synthesize base pronunciations,
then applies data augmentation to create 50 diverse samples per letter.
"""

import os
import random

import numpy as np
import scipy.io.wavfile as wavfile
import torch
import torchaudio
import torchaudio.transforms as T

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TARGET_SR = 16000
DURATION_SAMPLES = TARGET_SR  # 1 second
SAMPLES_PER_LETTER = 50

# Phonetic spellings that Tacotron2 can reliably synthesize.
# Single characters often produce empty spectrograms, so we use spelled-out forms.
LETTER_TEXTS = {
    "A": ["ay.", "The letter ay."],
    "B": ["bee.", "The letter bee."],
    "C": ["see.", "The letter see."],
    "D": ["dee.", "The letter dee."],
    "E": ["ee.", "The letter ee."],
    "F": ["eff.", "The letter eff."],
    "G": ["jee.", "The letter jee."],
    "H": ["aych.", "The letter aych."],
    "I": ["eye.", "The letter eye."],
    "J": ["jay.", "The letter jay."],
    "K": ["kay.", "The letter kay."],
    "L": ["ell.", "The letter ell."],
    "M": ["emm.", "The letter emm."],
    "N": ["enn.", "The letter enn."],
    "O": ["ohh.", "The letter oh."],
    "P": ["pee.", "The letter pee."],
    "Q": ["cue.", "The letter cue."],
    "R": ["arr.", "The letter are."],
    "S": ["ess.", "The letter ess."],
    "T": ["tee.", "The letter tee."],
    "U": ["you.", "The letter you."],
    "V": ["vee.", "The letter vee."],
    "W": ["double you.", "The letter double you."],
    "X": ["ex.", "The letter ex."],
    "Y": ["why.", "The letter why."],
    "Z": ["zee.", "The letter zee."],
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_tacotron2():
    """Load Tacotron2 TTS pipeline from torchaudio."""
    bundle = torchaudio.pipelines.TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH
    processor = bundle.get_text_processor()
    tacotron2 = bundle.get_tacotron2().eval()
    vocoder = bundle.get_vocoder().eval()
    sample_rate = 22050  # Tacotron2 GriffinLim LJSpeech output rate
    return processor, tacotron2, vocoder, sample_rate


def synthesize(processor, tacotron2, vocoder, text):
    """Synthesize speech from text, returns waveform tensor at original SR."""
    with torch.no_grad():
        processed, lengths = processor(text)
        spec, spec_lengths, _ = tacotron2.infer(processed, lengths)
        waveform, _ = vocoder(spec, spec_lengths)
    return waveform.squeeze(0)  # (1, T) -> (T,) or (channels, T) -> keep correct


def resample_to_target(waveform, orig_sr):
    """Resample waveform to TARGET_SR."""
    if orig_sr == TARGET_SR:
        return waveform
    resampler = T.Resample(orig_freq=orig_sr, new_freq=TARGET_SR)
    return resampler(waveform)


def pad_or_trim(waveform, length=DURATION_SAMPLES):
    """Pad with zeros or trim waveform to exact length. Handles (C, T) or (T,)."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)  # (T,) -> (1, T)
    # Take first channel if multi-channel
    if waveform.shape[0] > 1:
        waveform = waveform[:1]
    t = waveform.shape[1]
    if t > length:
        waveform = waveform[:, :length]
    elif t < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - t))
    return waveform  # (1, T)


def normalize(waveform):
    """Peak-normalize to [-1, 1]."""
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform


def augment_speed(waveform, sr, factor):
    """Change speed by resampling: factor > 1 = faster/higher pitch."""
    intermediate_sr = int(sr * factor)
    resampler1 = T.Resample(orig_freq=sr, new_freq=intermediate_sr)
    resampler2 = T.Resample(orig_freq=intermediate_sr, new_freq=sr)
    return resampler2(resampler1(waveform))


def augment_volume(waveform, gain_db):
    """Apply volume change in dB."""
    gain = 10 ** (gain_db / 20.0)
    return waveform * gain


def augment_noise(waveform, snr_db):
    """Add white Gaussian noise at given SNR."""
    noise = torch.randn_like(waveform)
    signal_power = waveform.pow(2).mean()
    noise_power = noise.pow(2).mean()
    if noise_power == 0 or signal_power == 0:
        return waveform
    snr_linear = 10 ** (snr_db / 10.0)
    scale = torch.sqrt(signal_power / (snr_linear * noise_power))
    return waveform + noise * scale


def augment_time_shift(waveform, max_shift=800):
    """Circular time shift."""
    shift = random.randint(-max_shift, max_shift)
    return torch.roll(waveform, shifts=shift, dims=-1)


def generate_augmented_samples(base_waveforms, num_total):
    """Generate num_total augmented samples from list of base waveforms."""
    augmented = []

    # First include all base waveforms (unaugmented)
    for wf in base_waveforms:
        augmented.append(wf.clone())

    # Augmentation parameter pools
    speed_factors = [0.85, 0.9, 0.95, 1.05, 1.1, 1.15]
    volume_gains = [-6, -3, 3, 6]  # dB
    noise_snrs = [15, 20, 25, 30]

    while len(augmented) < num_total:
        base = random.choice(base_waveforms).clone()

        # Randomly apply 1-3 augmentations
        aug_types = random.sample(
            ["speed", "volume", "noise", "shift"],
            k=random.randint(1, 3),
        )

        for aug in aug_types:
            if aug == "speed":
                base = augment_speed(base, TARGET_SR, random.choice(speed_factors))
            elif aug == "volume":
                base = augment_volume(base, random.choice(volume_gains))
            elif aug == "noise":
                base = augment_noise(base, random.choice(noise_snrs))
            elif aug == "shift":
                base = augment_time_shift(base)

        augmented.append(base)

    return augmented[:num_total]


def main():
    print("Loading Tacotron2 model...")
    processor, tacotron2, vocoder, orig_sr = load_tacotron2()
    print(f"Model loaded. Original sample rate: {orig_sr}")

    os.makedirs(DATA_DIR, exist_ok=True)

    for letter, texts in LETTER_TEXTS.items():
        letter_dir = os.path.join(DATA_DIR, letter)
        os.makedirs(letter_dir, exist_ok=True)

        print(f"Generating letter {letter}...")

        # Synthesize base waveforms from different text variants
        base_waveforms = []
        for text in texts:
            try:
                raw_wf = synthesize(processor, tacotron2, vocoder, text)
                wf = resample_to_target(raw_wf, orig_sr)
                wf = pad_or_trim(wf)
                wf = normalize(wf)
                # Check if waveform has actual content
                if wf.abs().max() > 0.01:
                    base_waveforms.append(wf)
                else:
                    print(f"  Warning: empty waveform for '{text}', skipping")
            except Exception as e:
                print(f"  Error synthesizing '{text}': {e}")

        if not base_waveforms:
            print(f"  ERROR: No valid base waveforms for {letter}!")
            continue

        print(f"  {len(base_waveforms)} base waveforms, augmenting to {SAMPLES_PER_LETTER}...")

        # Generate augmented samples
        all_samples = generate_augmented_samples(base_waveforms, SAMPLES_PER_LETTER)

        # Save all samples
        for i, wf in enumerate(all_samples):
            wf = pad_or_trim(wf)
            wf = normalize(wf)
            # Clamp to prevent overflow
            wf = wf.clamp(-1.0, 1.0)
            out_path = os.path.join(letter_dir, f"sample_{i + 1:03d}.wav")
            # Save as 16-bit PCM WAV using scipy
            audio_np = (wf.squeeze(0).numpy() * 32767).astype(np.int16)
            wavfile.write(out_path, TARGET_SR, audio_np)

        print(f"  Saved {len(all_samples)} samples to {letter_dir}")

    print("\nData generation complete!")
    total = sum(
        len(os.listdir(os.path.join(DATA_DIR, d)))
        for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    print(f"Total samples: {total}")


if __name__ == "__main__":
    main()

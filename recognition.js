/**
 * recognition.js — Browser-side letter pronunciation recognition.
 *
 * Records audio via MediaRecorder, extracts MFCC features in pure JS
 * (matching librosa defaults), and classifies via ONNX Runtime Web.
 */

/* global ort */

(function () {
  "use strict";

  const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const SR = 16000;
  const N_FFT = 512;
  const HOP_LENGTH = 400;
  const N_MELS = 40;
  const N_MFCC = 13;
  const N_FRAMES = 40;
  const DURATION = SR; // 1 second of samples

  // ── Mel filterbank (computed once) ─────────────────────────────────

  // Mel scale matching librosa defaults (htk=False): piecewise linear/log.
  // Below 1000 Hz: linear (each mel = 200/3 Hz).
  // Above 1000 Hz: logarithmic.
  var F_SP = 200.0 / 3.0;
  var MIN_LOG_HZ = 1000.0;
  var MIN_LOG_MEL = MIN_LOG_HZ / F_SP;           // 15.0
  var LOG_STEP = Math.log(6.4) / 27.0;           // ~0.0687

  function hzToMel(hz) {
    if (hz < MIN_LOG_HZ) {
      return hz / F_SP;
    }
    return MIN_LOG_MEL + Math.log(hz / MIN_LOG_HZ) / LOG_STEP;
  }

  function melToHz(mel) {
    if (mel < MIN_LOG_MEL) {
      return mel * F_SP;
    }
    return MIN_LOG_HZ * Math.exp((mel - MIN_LOG_MEL) * LOG_STEP);
  }

  /**
   * Build a mel filterbank matrix matching librosa.filters.mel with norm='slaney'.
   * Returns a 2D array [N_MELS][nBins] where nBins = N_FFT/2+1.
   */
  function buildMelFilterbank() {
    const nBins = N_FFT / 2 + 1; // 257
    const fMin = 0.0;
    const fMax = SR / 2.0; // 8000

    const melMin = hzToMel(fMin);
    const melMax = hzToMel(fMax);

    // N_MELS + 2 equally spaced points in mel scale
    const melPoints = new Float64Array(N_MELS + 2);
    for (let i = 0; i < N_MELS + 2; i++) {
      melPoints[i] = melMin + (i * (melMax - melMin)) / (N_MELS + 1);
    }

    // Convert mel points back to Hz, then to FFT bin indices (float)
    const hzPoints = melPoints.map(melToHz);
    const binFreqs = new Float64Array(nBins);
    for (let i = 0; i < nBins; i++) {
      binFreqs[i] = (i * SR) / N_FFT;
    }

    // Build triangular filters (matching librosa: weight = max(0, min(lower, upper)))
    const filterbank = [];
    for (let m = 0; m < N_MELS; m++) {
      const row = new Float64Array(nBins);
      const fLeft = hzPoints[m];
      const fCenter = hzPoints[m + 1];
      const fRight = hzPoints[m + 2];
      var fdiffLower = fCenter - fLeft;
      var fdiffUpper = fRight - fCenter;

      for (let k = 0; k < nBins; k++) {
        const freq = binFreqs[k];
        var lower = fdiffLower > 0 ? (freq - fLeft) / fdiffLower : 0;
        var upper = fdiffUpper > 0 ? (fRight - freq) / fdiffUpper : 0;
        row[k] = Math.max(0, Math.min(lower, upper));
      }

      // Slaney normalization: multiply by 2 / (fRight - fLeft)
      const enorm = 2.0 / (fRight - fLeft);
      for (let k = 0; k < nBins; k++) {
        row[k] *= enorm;
      }

      filterbank.push(row);
    }

    return filterbank;
  }

  // ── FFT (radix-2 Cooley-Tukey) ────────────────────────────────────

  function fft(re, im) {
    const n = re.length;
    if (n === 1) return;

    // Bit-reversal permutation
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }
      j ^= bit;
      if (i < j) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
    }

    // Butterfly
    for (let len = 2; len <= n; len <<= 1) {
      const halfLen = len >> 1;
      const angle = (-2.0 * Math.PI) / len;
      const wRe = Math.cos(angle);
      const wIm = Math.sin(angle);

      for (let i = 0; i < n; i += len) {
        let curRe = 1.0;
        let curIm = 0.0;
        for (let j = 0; j < halfLen; j++) {
          const tRe = curRe * re[i + j + halfLen] - curIm * im[i + j + halfLen];
          const tIm = curRe * im[i + j + halfLen] + curIm * re[i + j + halfLen];
          re[i + j + halfLen] = re[i + j] - tRe;
          im[i + j + halfLen] = im[i + j] - tIm;
          re[i + j] += tRe;
          im[i + j] += tIm;
          const newCurRe = curRe * wRe - curIm * wIm;
          curIm = curRe * wIm + curIm * wRe;
          curRe = newCurRe;
        }
      }
    }
  }

  // ── MFCC extraction ───────────────────────────────────────────────

  /**
   * Compute Hann window of given length.
   */
  function hannWindow(length) {
    const win = new Float64Array(length);
    for (let i = 0; i < length; i++) {
      win[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / length));
    }
    return win;
  }

  /**
   * Compute MFCC features from PCM audio (Float32Array at 16kHz).
   * Matches librosa.feature.mfcc with center=True, power_to_db (top_db=80),
   * norm='ortho' DCT and slaney mel norm.
   * Returns Float32Array of shape [N_FRAMES, N_MFCC] = [40, 13] = 520 values.
   */
  function computeMFCC(pcm, melFilterbank) {
    const nBins = N_FFT / 2 + 1;
    const window = hannWindow(N_FFT);

    // Center-pad signal with zeros (matching librosa center=True, pad_mode='constant')
    var padLen = Math.floor(N_FFT / 2);
    var padded = new Float32Array(pcm.length + 2 * padLen);
    padded.set(pcm, padLen);

    // Number of frames
    const numFrames = Math.min(
      N_FRAMES,
      Math.floor((padded.length - N_FFT) / HOP_LENGTH) + 1
    );

    // Step 1: Compute mel dB energies for ALL frames
    var allMelDB = [];
    for (let frame = 0; frame < numFrames; frame++) {
      const offset = frame * HOP_LENGTH;

      // Apply window and prepare FFT input
      const re = new Float64Array(N_FFT);
      const im = new Float64Array(N_FFT);
      for (let i = 0; i < N_FFT; i++) {
        const idx = offset + i;
        re[i] = idx < padded.length ? padded[idx] * window[i] : 0.0;
      }

      // FFT
      fft(re, im);

      // Power spectrum (magnitude squared)
      const power = new Float64Array(nBins);
      for (let k = 0; k < nBins; k++) {
        power[k] = re[k] * re[k] + im[k] * im[k];
      }

      // Apply mel filterbank and convert to dB
      const melEnergies = new Float64Array(N_MELS);
      for (let m = 0; m < N_MELS; m++) {
        let sum = 0.0;
        const row = melFilterbank[m];
        for (let k = 0; k < nBins; k++) {
          sum += row[k] * power[k];
        }
        // power_to_db: 10 * log10(max(S, amin)), ref=1.0
        melEnergies[m] = 10.0 * Math.log10(Math.max(sum, 1e-10));
      }
      allMelDB.push(melEnergies);
    }

    // Step 2: Apply top_db=80 clipping (matching librosa power_to_db top_db=80)
    var globalMax = -Infinity;
    for (let f = 0; f < numFrames; f++) {
      for (let m = 0; m < N_MELS; m++) {
        if (allMelDB[f][m] > globalMax) globalMax = allMelDB[f][m];
      }
    }
    var dbFloor = globalMax - 80.0;
    for (let f = 0; f < numFrames; f++) {
      for (let m = 0; m < N_MELS; m++) {
        if (allMelDB[f][m] < dbFloor) allMelDB[f][m] = dbFloor;
      }
    }

    // Step 3: DCT-II with 'ortho' normalization → first N_MFCC coefficients
    const mfcc = new Float32Array(N_FRAMES * N_MFCC);
    for (let frame = 0; frame < numFrames; frame++) {
      var melEnergies = allMelDB[frame];
      for (let k = 0; k < N_MFCC; k++) {
        let sum = 0.0;
        for (let n = 0; n < N_MELS; n++) {
          sum += melEnergies[n] * Math.cos((Math.PI * k * (n + 0.5)) / N_MELS);
        }
        // Ortho normalization
        if (k === 0) {
          sum *= Math.sqrt(1.0 / N_MELS);
        } else {
          sum *= Math.sqrt(2.0 / N_MELS);
        }
        mfcc[frame * N_MFCC + k] = sum;
      }
    }

    // Remaining frames are zero-padded (Float32Array default)
    return mfcc;
  }

  // ── Audio recording ───────────────────────────────────────────────

  let audioContext = null;
  let mediaStream = null;

  async function startRecording() {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, sampleRate: SR },
    });
    // Use native sample rate for reliable audio capture; resample to 16kHz later
    audioContext = new AudioContext();
    // Resume AudioContext in case browser autoplay policy suspended it
    if (audioContext.state === "suspended") {
      await audioContext.resume();
    }
    const source = audioContext.createMediaStreamSource(mediaStream);
    const processor = audioContext.createScriptProcessor(4096, 1, 1);

    const chunks = [];
    processor.onaudioprocess = function (e) {
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    source.connect(processor);
    processor.connect(audioContext.destination);

    return { source, processor, chunks };
  }

  async function stopRecording(recording) {
    recording.processor.disconnect();
    recording.source.disconnect();

    if (mediaStream) {
      mediaStream.getTracks().forEach(function (t) {
        t.stop();
      });
      mediaStream = null;
    }

    // Concatenate chunks
    const totalLength = recording.chunks.reduce(
      function (sum, c) { return sum + c.length; }, 0
    );
    const fullBuffer = new Float32Array(totalLength);
    let offset = 0;
    for (let i = 0; i < recording.chunks.length; i++) {
      fullBuffer.set(recording.chunks[i], offset);
      offset += recording.chunks[i].length;
    }

    // Resample to 16kHz if needed using OfflineAudioContext
    const nativeSR = audioContext.sampleRate;
    console.log("[DEBUG] AudioContext sampleRate=" + nativeSR + " chunks=" + recording.chunks.length + " totalSamples=" + totalLength);
    audioContext.close();
    audioContext = null;

    if (Math.abs(nativeSR - SR) < 1) {
      return padOrTrim(fullBuffer);
    }

    const targetLength = Math.round((fullBuffer.length * SR) / nativeSR);
    const offlineCtx = new OfflineAudioContext(1, targetLength, SR);
    const buffer = offlineCtx.createBuffer(1, fullBuffer.length, nativeSR);
    buffer.getChannelData(0).set(fullBuffer);
    const src = offlineCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(offlineCtx.destination);
    src.start();
    const rendered = await offlineCtx.startRendering();
    return padOrTrim(rendered.getChannelData(0));
  }

  function padOrTrim(pcm) {
    if (pcm.length >= DURATION) {
      return pcm.slice(0, DURATION);
    }
    const padded = new Float32Array(DURATION);
    padded.set(pcm);
    return padded;
  }

  // ── ONNX inference ────────────────────────────────────────────────

  let session = null;

  async function loadModel(modelPath) {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/";
    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ["wasm"],
    });
  }

  async function predict(mfccData) {
    const inputTensor = new ort.Tensor("float32", mfccData, [1, 1, N_FRAMES, N_MFCC]);
    const results = await session.run({ input: inputTensor });
    const outputKey = session.outputNames[0];
    const logits = results[outputKey].data;

    // Softmax
    let maxLogit = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sumExp = 0;
    for (let i = 0; i < logits.length; i++) {
      exps[i] = Math.exp(logits[i] - maxLogit);
      sumExp += exps[i];
    }

    let bestIdx = 0;
    let bestProb = 0;
    for (let i = 0; i < exps.length; i++) {
      const prob = exps[i] / sumExp;
      if (prob > bestProb) {
        bestProb = prob;
        bestIdx = i;
      }
    }

    return { letter: LETTERS[bestIdx], confidence: bestProb };
  }

  // ── UI initialization ─────────────────────────────────────────────

  const melFilterbank = buildMelFilterbank();

  function initRecognition() {
    var recordBtn = document.getElementById("recordBtn");
    var resultBox = document.getElementById("recognitionResult");

    if (!recordBtn || !resultBox) return;

    // Determine model path relative to the page
    var modelPath = "model/letter_cnn.onnx";

    var recording = null;
    var modelLoaded = false;

    // Load model eagerly
    loadModel(modelPath)
      .then(function () {
        modelLoaded = true;
        recordBtn.disabled = false;
      })
      .catch(function (err) {
        resultBox.textContent = "模型加载失败: " + err.message;
      });

    // Press to start recording
    var recordingReady = null; // Promise that resolves when recording is ready
    function onDown(e) {
      e.preventDefault();
      if (!modelLoaded) return;
      recordBtn.classList.add("recording");
      recordBtn.textContent = "松开识别";
      resultBox.textContent = "正在录音...";
      recordingReady = startRecording()
        .then(function (rec) {
          recording = rec;
        })
        .catch(function (err) {
          resultBox.textContent = "麦克风访问失败: " + err.message;
          recordBtn.classList.remove("recording");
          recordBtn.textContent = "按住录音";
        });
    }

    // Release to stop and classify
    function onUp(e) {
      e.preventDefault();
      if (!recordingReady) return;
      recordBtn.classList.remove("recording");
      recordBtn.textContent = "按住录音";
      resultBox.textContent = "识别中...";

      // Wait for recording to be ready before stopping
      var readyPromise = recordingReady;
      recordingReady = null;

      readyPromise.then(function () {
        if (!recording) return;
        var rec = recording;
        recording = null;
        return stopRecording(rec);
      }).then(function (pcm) {
        if (!pcm) return;
          // Debug: audio stats
          var pcmMin = Infinity, pcmMax = -Infinity, pcmSum = 0;
          for (var i = 0; i < pcm.length; i++) {
            if (pcm[i] < pcmMin) pcmMin = pcm[i];
            if (pcm[i] > pcmMax) pcmMax = pcm[i];
            pcmSum += pcm[i] * pcm[i];
          }
          var pcmRms = Math.sqrt(pcmSum / pcm.length);
          console.log("[DEBUG] PCM: len=" + pcm.length + " min=" + pcmMin.toFixed(4) +
            " max=" + pcmMax.toFixed(4) + " rms=" + pcmRms.toFixed(6));

          // Silence detection: if RMS is too low, warn user instead of classifying
          if (pcmRms < 0.005) {
            resultBox.innerHTML =
              '<span class="result-letter" style="color:#e74c3c">?</span>' +
              '<span class="result-confidence">未检测到声音，请检查麦克风权限并靠近麦克风说话</span>';
            return;
          }

          var mfcc = computeMFCC(pcm, melFilterbank);

          // Debug: MFCC stats
          var mfccMin = Infinity, mfccMax = -Infinity;
          for (var j = 0; j < mfcc.length; j++) {
            if (mfcc[j] < mfccMin) mfccMin = mfcc[j];
            if (mfcc[j] > mfccMax) mfccMax = mfcc[j];
          }
          console.log("[DEBUG] MFCC: min=" + mfccMin.toFixed(2) + " max=" + mfccMax.toFixed(2));
          console.log("[DEBUG] MFCC[0]:", Array.from(mfcc.slice(0, N_MFCC)).map(function(v){return v.toFixed(2)}).join(", "));

          return predict(mfcc).then(function (result) {
            result._debug = "PCM rms=" + pcmRms.toFixed(4) +
              " | MFCC range=[" + mfccMin.toFixed(1) + "," + mfccMax.toFixed(1) + "]";
            return result;
          });
        })
        .then(function (result) {
          if (!result) return;
          var pct = (result.confidence * 100).toFixed(1);
          resultBox.innerHTML =
            '<span class="result-letter">' + result.letter + "</span>" +
            '<span class="result-confidence">置信度: ' + pct + "%</span>" +
            '<br><small style="color:#888;font-size:0.75rem">' + result._debug + "</small>";
        })
        .catch(function (err) {
          resultBox.textContent = "识别失败: " + err.message;
        });
    }

    // Support both mouse and touch
    recordBtn.addEventListener("mousedown", onDown);
    recordBtn.addEventListener("mouseup", onUp);
    recordBtn.addEventListener("mouseleave", function (e) {
      if (recording || recordingReady) onUp(e);
    });
    recordBtn.addEventListener("touchstart", onDown);
    recordBtn.addEventListener("touchend", onUp);
    recordBtn.addEventListener("touchcancel", function (e) {
      if (recording || recordingReady) onUp(e);
    });
  }

  // Auto-initialize when DOM is ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initRecognition);
  } else {
    initRecognition();
  }
})();

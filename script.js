const alphabetItems = [
  { letter: "A", letterPronunciation: "/eɪ/" },
  { letter: "B", letterPronunciation: "/biː/" },
  { letter: "C", letterPronunciation: "/siː/" },
  { letter: "D", letterPronunciation: "/diː/" },
  { letter: "E", letterPronunciation: "/iː/" },
  { letter: "F", letterPronunciation: "/ɛf/" },
  { letter: "G", letterPronunciation: "/dʒiː/" },
  { letter: "H", letterPronunciation: "/eɪtʃ/" },
  { letter: "I", letterPronunciation: "/aɪ/" },
  { letter: "J", letterPronunciation: "/dʒeɪ/" },
  { letter: "K", letterPronunciation: "/keɪ/" },
  { letter: "L", letterPronunciation: "/ɛl/" },
  { letter: "M", letterPronunciation: "/ɛm/" },
  { letter: "N", letterPronunciation: "/ɛn/" },
  { letter: "O", letterPronunciation: "/oʊ/" },
  { letter: "P", letterPronunciation: "/piː/" },
  { letter: "Q", letterPronunciation: "/kjuː/" },
  { letter: "R", letterPronunciation: "/ɑr/" },
  { letter: "S", letterPronunciation: "/ɛs/" },
  { letter: "T", letterPronunciation: "/tiː/" },
  { letter: "U", letterPronunciation: "/juː/" },
  { letter: "V", letterPronunciation: "/viː/" },
  { letter: "W", letterPronunciation: "/ˈdʌbəl.juː/" },
  { letter: "X", letterPronunciation: "/ɛks/" },
  { letter: "Y", letterPronunciation: "/waɪ/" },
  { letter: "Z", letterPronunciation: "/ziː/" }
];

const state = {
  showUppercaseLetters: true,
  showLetterPronunciation: true,
  cards: shuffleArray([...alphabetItems])
};

const letterGrid = document.getElementById("letterGrid");
const shuffleBtn = document.getElementById("shuffleBtn");
const toggleLetterPronBtn = document.getElementById("toggleLetterPronBtn");
const toggleLetterCaseBtn = document.getElementById("toggleLetterCaseBtn");
const supportsSpeechSynthesis = "speechSynthesis" in window;

function shuffleArray(items) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

function updateToggleLabels() {
  toggleLetterPronBtn.textContent = state.showLetterPronunciation
    ? "隐藏字母的发音"
    : "显示字母的发音";

  toggleLetterCaseBtn.textContent = state.showUppercaseLetters
    ? "切换为小写字母"
    : "切换为大写字母";
}

function createCardHTML(item) {
  const letterPronClass = state.showLetterPronunciation ? "" : "hidden-pronunciation";
  const disabledAttr = supportsSpeechSynthesis ? "" : "disabled";
  const iconLabel = "&#128266;";
  const displayLetter = state.showUppercaseLetters ? item.letter : item.letter.toLowerCase();

  return `
    <article class="card">
      <div class="entry-row">
        <h2 class="letter">${displayLetter}</h2>
        <p class="pronunciation ${letterPronClass}">${item.letterPronunciation}</p>
        <button class="speak-btn" type="button" aria-label="朗读字母 ${displayLetter}" title="朗读字母" data-speak-type="letter" data-letter="${displayLetter}" ${disabledAttr}>${iconLabel}</button>
      </div>
    </article>
  `;
}

function renderCards() {
  letterGrid.innerHTML = state.cards.map(createCardHTML).join("");
}

function pickVoice() {
  const voices = window.speechSynthesis.getVoices();
  if (!voices.length) {
    return null;
  }

  return (
    voices.find((voice) => voice.lang.toLowerCase().startsWith("en-us")) ||
    voices.find((voice) => voice.lang.toLowerCase().startsWith("en")) ||
    voices[0]
  );
}

function speakText(text) {
  if (!supportsSpeechSynthesis) {
    return;
  }

  window.speechSynthesis.cancel();

  const utterance = new SpeechSynthesisUtterance(text);
  const voice = pickVoice();
  if (voice) {
    utterance.voice = voice;
    utterance.lang = voice.lang;
  } else {
    utterance.lang = "en-US";
  }

  utterance.rate = 0.8;
  utterance.pitch = 1;
  window.speechSynthesis.speak(utterance);
}

shuffleBtn.addEventListener("click", () => {
  state.cards = shuffleArray(state.cards);
  renderCards();
});

toggleLetterPronBtn.addEventListener("click", () => {
  state.showLetterPronunciation = !state.showLetterPronunciation;
  updateToggleLabels();
  renderCards();
});

toggleLetterCaseBtn.addEventListener("click", () => {
  state.showUppercaseLetters = !state.showUppercaseLetters;
  updateToggleLabels();
  renderCards();
});

letterGrid.addEventListener("click", (event) => {
  const target = event.target;
  if (!(target instanceof HTMLButtonElement)) {
    return;
  }

  if (!target.classList.contains("speak-btn")) {
    return;
  }

  const speakType = target.dataset.speakType;
  if (speakType === "letter") {
    const letter = target.dataset.letter || "";
    speakText(`${letter}.`);
  }
});

if (supportsSpeechSynthesis) {
  // Trigger voice list loading in browsers that load voices asynchronously.
  window.speechSynthesis.getVoices();
  window.speechSynthesis.addEventListener("voiceschanged", () => {
    window.speechSynthesis.getVoices();
  });
}

updateToggleLabels();
renderCards();

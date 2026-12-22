# NS5009 · Ethical Application of AI in Biological Sciences and Healthcare

Public Colab labs and open teaching datasets for NS5009 (City University of Hong Kong, Department of Neuroscience).

## Tutorial 3 · Voice-Based Respiratory Screening (`coswara_voice_lab.ipynb`)

- **Open in Colab:** https://colab.research.google.com/github/qihongl/NS5009/blob/main/coswara_voice_lab.ipynb
- **Data (`data/coswara_subset/`, 3.63 MB):**
  - `metadata.csv`: 246 quality-verified distinct participants (123 COVID-positive, 123 healthy) from six official Coswara collection batches (`20200820`, `20210406`, `20210507`, `20210603`, `20210618`, `20210630`).
  - `embeddings.npz`: Loudness-normalized `openai/whisper-tiny` encoder embeddings (384-D mean-pooled) across `counting-normal`, `vowel-a`, and `cough-heavy`.
  - `samples/`: 12 human-verified (`QUALITY == 2`) 16 kHz mono WAV counting-speech clips (6 COVID-positive, 6 healthy) for live playback, spectrogram inspection, and live Whisper embedding verification.

## Data Provenance and Attribution

All audio clips, clinical status labels, demographic fields, and audio quality labels derive directly from **Project Coswara** (Indian Institute of Science, Bangalore), licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**:

- Repository: https://github.com/iiscleap/Coswara-Data
- Data descriptor: Bhattacharya, D., Sharma, N. K., Dutta, D., Chetupalli, S. R., Mote, P., Ganapathy, S., Chandrakiran, C., Nori, S., Suhail, K. K., Gonuguntla, S., & Alagesan, M. (2023). Coswara: A respiratory sounds and symptoms dataset for remote screening of SARS-CoV-2 infection. *Scientific Data*, 10, 397. https://doi.org/10.1038/s41597-023-02266-0

Original recordings were resampled to 16 kHz mono 16-bit PCM WAV for lightweight classroom download; no synthetic audio or labels were added.

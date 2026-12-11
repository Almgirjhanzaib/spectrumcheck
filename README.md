# SpectrumCheck — spotting AI-generated images by their frequency fingerprint

Machine Learning course project · Alamgir Jahanzaib · SZABIST University, Islamabad

**Live demo:** open `index.html` (GitHub Pages). Drop an image to see its 32 × 32 input, its frequency fingerprint map and a real-vs-AI score. Everything runs in your browser; nothing is uploaded.

## Results (CIFAKE, 19,622 unseen test images)

| Model | AUC | Accuracy |
|---|---|---|
| Pixels + fingerprint, gradient boosting | 0.972 | 91.2% |
| Browser model (logistic regression, 23 KB) | 0.893 | 81.8% |

- Resizing erases the fingerprint (AUC 0.53); training on degraded copies recovers 0.88.
- A new generator (StyleGAN faces) needs retraining: native 32 px crops reach AUC 0.81.

## Files

- `index.html` — browser test page (self-contained)
- `SpectrumCheck_AI_Image_Detection.ipynb` — full code and outputs (scikit-learn)
- `spectrumcheck_lite.json` — exported weights of the browser model

## Data

CIFAKE (Bird & Lotfi, IEEE Access 2024) and 140k Real and Fake Faces, both downloaded by the notebook from Hugging Face.

**Limitation:** trained on 32 px images from Stable Diffusion v1.4, so scores on everyday photos are a demonstration, not a verdict.

# DeepFake Detection with rPPG

Generative models can fake a face, but they struggle to fake the faint colour
changes that blood flow causes in skin. This project uses that signal as
evidence: it recovers a pulse trace (remote photoplethysmography, **rPPG**)
from 14 small skin regions of the face, turns it into time-frequency heatmaps,
and lets a **CNN + Vision Transformer** fusion model decide whether the video
is real or manipulated.

Built for my Master's thesis at FZI Forschungszentrum Informatik, Karlsruhe.

```mermaid
flowchart LR
    V[Video<br/>10 s windows] --> F[Face tracking<br/>dlib, 81 landmarks]
    F --> R[14 skin regions<br/>forehead · cheeks]
    R --> P[POS rPPG<br/>per region]
    P --> H[Heatmaps<br/>signal + CWT scaleogram]
    H --> C[CNN branch]
    H --> T[ViT branch]
    C --> X[Fusion head]
    T --> X
    X --> O[Real / fake<br/>per window]
```

## Pipeline

1. **Windows.** Each video is cut into 10-second windows (30 fps).
2. **Faces.** dlib detects faces every few frames; an IoU tracker keeps a
   stable ID per face, so videos with several people work.
3. **Regions.** 81-point landmarks define the forehead and both cheeks, which
   are split into 14 sub-regions (6 forehead, 4 per cheek).
4. **Pulse.** The POS algorithm (Wang et al., 2017) turns each region's mean
   colour over time into an rPPG signal. Heart rate and SNR are estimated
   from its spectrum (0.8–3 Hz).
5. **Heatmaps.** For each window, the 14 signals and their continuous wavelet
   transforms (Morlet) are stacked into a 2-channel heatmap.
6. **Classify.** A small CNN (pre-trained first) and a ViT-B/16 (timm) encode
   the heatmap; their features are concatenated and a fusion head outputs the
   probability that the window is fake.

## Files

| File | What it does |
| --- | --- |
| `main.py` | Batch pipeline: videos → rPPG → heatmaps |
| `pipeline_controller.py` | Windows, face tracking, per-region processing |
| `face_processor.py` | Landmarks and skin sub-regions |
| `signal_processor.py` | POS rPPG, FFT heart rate / SNR, CWT |
| `POS_WANG.py` | POS algorithm, adapted from [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) (see its license) |
| `train_heatmap_classifier.py` | CNN and hybrid CNN + ViT models, training |
| `infer.py` | Inference on heatmaps or raw videos, ROC / AUC |
| `visualisation.py` | Heatmap plots per window |

## Usage

```bash
conda env create -f environment.yml && conda activate rppg_pipeline

# 1. Extract rPPG heatmaps (edit batch_config.json first)
python main.py --config batch_config.json

# 2. Train the hybrid model on the heatmaps
python train_heatmap_classifier.py --base-dir /path/to/output --cnn-model cnn.pth

# 3. Run on a video
python infer.py --predictor shape_predictor_81_face_landmarks.dat \
  --cnn-model cnn.pth --hybrid-model hybrid_model.pth --video clip.mp4
```

The 81-point landmark model (`shape_predictor_81_face_landmarks.dat`) is
available separately. Trained weights and the dataset are not included.

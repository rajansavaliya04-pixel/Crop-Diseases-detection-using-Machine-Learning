# 🌱 Plant Care AI: Crop Disease Detection Using Machine Learning

A university project that identifies crop diseases from a photo of a plant or leaf and suggests treatment and prevention steps.

## Features

- **Image classification** with EfficientNetV2-B0 (transfer learning) across 198 classes
- **Offline treatment guide** with causes, symptoms, pesticide active ingredients, organic options, farm practices and prevention
- **Optional AI report** from the Google Gemini API, adding soil, water, sunlight and nutrient advice
- **Low-confidence safety check** that hides pesticide suggestions below 50% confidence
- **TensorFlow Lite export** (6.9 MB) for on-device use
- **Gradio web app** that opens on a phone through a shareable link

## How it works

```mermaid
flowchart LR
    A[Plant photo] --> B[Image classifier]
    B --> C[Top 3 predictions]
    C --> D{AI report selected<br>and available?}
    D -- No --> E[Offline guide]
    D -- Yes --> F[Gemini analyses photo<br>and predictions]
    E --> G[Report]
    F --> G
```

The classifier and guide need no internet connection. The Gemini report does. The current web app runs in Google Colab.

## Model and training

| Item | Details |
|---|---|
| Base model | EfficientNetV2-B0, pretrained on ImageNet |
| Input size | 224 × 224 RGB |
| Images found | 144,751 |
| Images used | 68,836 (classes with at least 20 images, at most 1,000 per class) |
| Split | 58,510 training / 10,326 validation (stratified) |
| Stage 1 | Train the new classification layer |
| Stage 2 | Fine-tune the top layers of the base model (BatchNorm frozen) |
| Imbalance handling | Balanced class weights |
| Augmentation | Flip, rotation, zoom, shift, contrast, brightness, noise, random cutout |

## Results

| Metric | Value |
|---|---|
| Validation accuracy after stage 2 | 70.7% |
| Validation accuracy after an extra fine-tuning step | 73.1% |
| TFLite and Keras top-1 agreement | 92 of 100 validation images |
| TFLite inference time (Colab CPU) | about 52 ms per image |

The validation set was also used for early stopping, so these figures are not from an independent test set. Real-world field accuracy has not yet been properly measured.

## Limitations

- Some classes are duplicates with different spellings (for example `pepper_bell` and `pepper_,_bell`), which causes confusion between them.
- Several classes scored 0% on validation.
- The model can be confidently wrong.
- The offline guide covers 18 healthy classes and gives specific advice for 124 disease or pest classes. Another 28 get general advice and 28 have no entry.

## Project structure

```
├── crop_disease_detection.ipynb   # data preparation, training, evaluation, web app
├── plant_kb.py                    # offline disease and treatment guide
├── requirements.txt
└── README.md
```

## How to run

The notebook is written for Google Colab with a GPU.

1. Open `crop_disease_detection.ipynb` in Colab and select **Runtime → Change runtime type → GPU**.
2. Put your dataset zip in Google Drive as `agri_foundation_v1.zip`, with one folder of images per class under `agri_foundation_v1/data/`.
3. For the AI report, add `GEMINI_API_KEY` under Colab **Secrets**. Never write the key in the code.
4. Run the cells in order. The optional field-photo cells (7c, 7d) need your own labelled photos.
5. After a restart, run only the **Quick Start** cell to load the saved model and launch the app.

The dataset and trained model are not included in this repository.

## Future work

- Merge duplicate class names and retrain
- Collect real field photos across many classes and evaluate on a separate test set
- Add guide entries for the remaining classes
- Build an Android app using the TFLite model

## Disclaimer

This is an educational project, not a substitute for professional diagnosis. Check with a local agriculture officer and follow product labels and local rules before using any pesticide.

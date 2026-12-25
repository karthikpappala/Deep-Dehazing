# Deep Dehazing

## Problem

Haze reduces contrast and hides image detail. The project makes restoration and side-by-side evaluation available through a web interface.

## Approach

Use a U-Net decoder with a MobileNetV2 encoder, train on paired examples, and expose restoration, synthetic haze, and evaluation workflows in Flask.

## Results

The original example below reports **20.531 dB PSNR** and **0.9109 SSIM** on one example. The image shows actual input and target pairs captured from the training notebook.

![Saved notebook visualization of hazy training inputs and their targets.](docs/project-output.png)

*Saved notebook visualization of hazy training inputs and their targets.*

## Project notes

A complete Image Dehazing pipeline built with deep learning models, featuring an interactive web dashboard for processing hazy images and restoring clear visibility. This project addresses the critical need for image dehazing in the Indian context, particularly during North Indian winters when dense fog and smog severely reduce visibility due to stubble burning and temperature inversion.

## 🎥 Video Demo
[Watch the complete demonstration](https://drive.google.com/file/d/1BAEDdprZNxWiXhz6eFsswltX_TPUUi6X/view?usp=sharing)

## Problem Overview

In the Indian context, image dehazing is especially important during North Indian winters, when dense fog and smog severely reduce visibility due to stubble burning and temperature inversion. It helps improve road safety, railway monitoring, traffic surveillance, and drone-based inspection, enabling more reliable vision systems for transportation, law enforcement, and smart-city infrastructure.

## Core Features

The UI provides three comprehensive workflows:

1. **Hazy -> Dehazed output** - Direct dehazing of foggy/hazy images
2. **Clean -> Synthetic haze -> Dehazed output** - Generate artificial haze and then dehaze
3. **GT + Hazy -> Dehazed output + PSNR/SSIM** - Performance evaluation with metrics

## Technical Implementation

### U-Net Architecture with MobileNetV2 Encoder

The dehazing model utilizes a sophisticated U-Net architecture with the following key components:

- **Encoder**: MobileNetV2 backbone pre-trained on ImageNet for efficient feature extraction
- **Decoder**: U-Net decoder with skip connections for precise spatial reconstruction
- **Input/Output**: 3-channel RGB images at 384×384 resolution
- **Activation**: Sigmoid activation for normalized output in [0,1] range

### Multi-Component Loss Function

The model is trained using a weighted combination of three loss components:

1. **MSE Loss (20%)**: Pixel-level reconstruction accuracy
2. **L1 Loss (40%)**: Robust pixel-wise difference minimization  
3. **Perceptual Loss (40%)**: VGG16-based feature matching for visual fidelity

The perceptual loss utilizes features from VGG16 layers (conv1_2, conv2_2, conv3_3) to measure perceptual similarity between output and target images, enhancing the model's ability to capture higher-level features and maintain structural integrity.

### Hallucination Prevention

The model prioritizes strict structural fidelity to prevent AI "hallucination" artifacts:

- **Perceptual Loss**: Ensures preservation of original image structure and content
- **Skip Connections**: U-Net architecture maintains spatial information flow
- **Balanced Loss Weighting**: Prevents over-smoothing or artificial detail generation
- **Conservative Training**: Model learns to enhance rather than invent details

This approach ensures that the model enhances visibility without altering text, changing object shapes, or inventing textures that weren't present in the original hazy image.

### Performance Metrics

The model has been evaluated on standard datasets with the following sample results:

**Test Image Performance:**
- **PSNR**: 20.531 dB
- **SSIM**: 0.9109

![Ground Truth Image](gt2.jpeg)
*Ground Truth Image*

![Hazy Input Image](hazy2.jpeg)
*Hazy Input Image*

These metrics demonstrate the model's ability to restore image clarity while maintaining structural similarity to the ground truth.

## Project Structure

- `app.py` - Flask server + model loading + inference + metrics
- `templates/index.html` - Single-page UI (dark theme) with 3 sections
- `static/uploads/` - Saved uploads and generated outputs (auto-created)
- `dehazing_model_weights.pth` - Model weights (required)

## Evaluation Parameters

The model is evaluated against standard NTIRE challenge datasets:

- **I-Haze**: Indoor hazy images
- **N-Haze**: Natural outdoor hazy scenes  
- **Dense-Haze**: Dense fog conditions

**Metrics Used:**
- **PSNR (Peak Signal-to-Noise Ratio)**: Measures reconstruction quality
- **SSIM (Structural Similarity Index)**: Evaluates perceptual similarity

The model passes the "Hallucination Check" by prioritizing strict structural fidelity over artificially enhanced clarity metrics.

## Requirements

- Python 3.9+ recommended
- Packages:
  - `flask`
  - `torch`
  - `Pillow`
  - `numpy`
  - `segmentation-models-pytorch`

If you don’t have these installed yet, install with pip (example):

```bash
pip install flask torch pillow numpy segmentation-models-pytorch
```

## Run the app

From the project folder:

```bash
python app.py
```

Then open:

- `http://127.0.0.1:5000/`

## Using the UI

### 1) Input hazy -> output

- Upload a **hazy** image
- Click **Dehaze Image**
- The app shows the uploaded hazy image and the dehazed output

### 2) Input clean -> synthetic haze -> output

- Upload a **clean** image
- Click **Generate Synthetic Haze + Dehaze**
- The app shows:
  - Uploaded clean image
  - Synthetic hazy image (generated by the app)
  - Dehazed output

### 3) Ground truth + hazy -> output + metrics

- Upload a **ground truth (GT)** image
- Upload the corresponding **hazy** image
- Click **Predict + Compute Metrics**
- The app shows:
  - GT image
  - Hazy image
  - Dehazed output
  - PSNR and SSIM

## Notes on speed and output quality

- **GPU**: If CUDA is available, the app will automatically use it.
- **CPU**: Running on CPU can be slow for large images.
- **Tiled inference**: For larger images, the app uses overlapping tiles and blends results to improve detail and reduce artifacts.

## Troubleshooting

### Model file not found

If you get an error about missing weights, ensure this file exists in the project root:

- `dehazing_model_weights.pth`

### Outputs not showing

Outputs are written under:

- `static/uploads/`

If the folder is missing, the app will create it on startup.

### Metrics look wrong

- PSNR/SSIM are computed after resizing GT to match the output size (if needed).
- Use aligned GT/hazy pairs for meaningful metrics.

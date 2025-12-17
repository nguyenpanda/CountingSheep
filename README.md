# Sheep – A Traditional Image Processing Model for Measuring White Spread

This library was developed to address a practical problem in the **Sustainable Process Engineering (SPE) Laboratory**, led by Assoc. Prof. Phung Kim Le (former lecturer at HCMUT). It also served as a assignment project for the **Computer Vision course at Ho Chi Minh City University of Technology (HCMUT)**.

## Problem Context

In chemical and cosmetic research, measuring the **spreadability** and viscosity of creams is essential. Traditionally, this is done through the following protocol:

### Protocol

1. Use two glass slides.
1. Place a fixed amount of cream (0.1 g) on one slide.
1. Capture an image of the cream’s initial state.
1. Press the two slides together evenly (stabilizing the setup).
1. Place a 10 g weight on top for 1 minute.
1. Measure the spread area or length of the cream.

### Image Description

The images typically show two overlapping glass slides in the center, containing the compound to measure. The slides are placed on a black background (plastic sheet, paper, etc.), and a transparent ruler is included as a **reference scale**.

### Task

Using the ruler as a reference, compute the **area of the spread** compound automatically.

## Motivation

Step 6 has traditionally been **tedious and time-consuming**. In the past, each image was manually processed:

1. Imported into ImageJ.
1. Contours of the cream were manually traced.
1. Two points on the ruler were marked to calibrate scale.
1. The software calculated the area.

Processing a single image could take **5 to 10 minutes**, depending on the complexity of the sample. With this library, the **average processing time is reduced to ~3 seconds per image**.

## Challenges

- **Inconsistent image capture**: Variations in camera angle, lighting, and slide placement.
- **Irregular sample shapes**: Some spreads form unusual patterns (e.g., spider-web-like shapes) with low contrast against the background.
- **High noise levels**: Reflective surfaces of slides, uneven black backgrounds, and environmental light reflections make segmentation difficult—even for humans.

## Dataset

All data were captured under real experimental conditions. However, since the dataset is used for research and publication purposes, only a few sample images are publicly available. The remaining data will remain confidential and will not be released by the SPE laboratory.

The dataset consists of 150 images. Each sample includes two images: one taken before and one after applying the weight in step 5 of the protocol. Among these, 19 samples (38 images) have been manually processed using ImageJ to calculate the spread area. These manually processed images can serve as ground truth for comparison.

However, they should be used with caution, as inaccuracies can arise when selecting the reference points on the ruler. Due to perspective distortion, points further from the ruler may represent fewer pixels per centimeter than points closer to it.

## Installation

Setup Python virtual environment (`Python 3.10+`):

```bash
python -m venv .venv
pip install opencv-python numpy nguyenpanda matplotlib
```

### GUI Application

#### Run Python Demo Script

```bash
python main.py --dataset /path/to/images --topk 3 --shuffle
```

- `--dataset` (`-d`) : Top-level folder containing images.
- `--topk` (`-k`) : Number of top candidates to consider for automatic model ranking (max `9`, default: `3`).
- `--shuffle` : Optional flag to shuffle images before launching the GUI.

#### Mouse Interaction

- Left click: Add a point (manual mode only, up to `4` points).

#### Keyboard Shortcuts

| Key     | Action                                                        |
| ------- | ------------------------------------------------------------- |
| `m`     | Switch to manual mode (reset points)                          |
| `z`     | Undo last point (manual mode only)                            |
| `1`–`9` | Select candidate contour from model ranking (model mode only) |
| `y`     | Confirm selection (contour or manual points)                  |
| `b`     | Go back to the previous image                                 |
| `u`     | Undo selection for current image                              |
| `q`     | Quit the GUI                                                  |

#### Workflow

- GUI automatically detects the spread using the model and displays top-ranked contours.
- Switch to manual mode (`m`) if the automatic detection fails or needs correction.
- Confirm selection using y, navigate using `b` or `u`, or quit with `q`.
- Confirmed selections are drawn in green for visual verification.

#### Notes

- Model mode uses the top `topk` ranked contours to suggest the best spread region.
- Manual mode allows precise selection using `4` points on the image.
- Overlay includes helpful instructions, point numbers, and the current mode.

## Acknowledgements

- Special thanks to **Duong Dao Thuy Nguyen** - for suggesting this project topic and connecting us with Tuyen Boi Ly.
- **SPE Lab and Tuyen Boi Ly** – for granting permission to use the dataset.
- **Duc-Phuong Doan-Ngo** (Advanced Institute of Interdisciplinary Science and Technology, iST) – for providing valuable advice.

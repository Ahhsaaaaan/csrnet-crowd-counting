# CSRNet Crowd Counting — Density Heatmap Web App

A standalone **Flask** web application and inference pipeline for real-time crowd counting and density-map visualization using **CSRNet** (PyTorch, with automatic Apple Silicon MPS / CPU acceleration).

> **Related Project — [crowd-YOLO](https://github.com/Ahhsaaaaan/crowd-YOLO):**
> This repository is the density-estimation counterpart to [Ahhsaaaaan/crowd-YOLO](https://github.com/Ahhsaaaaan/crowd-YOLO). While `crowd-YOLO` handles real-time bounding-box detection, zone capacities, and crowd-flow tracking, `csrnet-crowd-counting` demonstrates **CSRNet** density estimation for heavily congested crowds where individual bounding-box detection degrades due to occlusion.

---

## Features

* **Web Dashboard (`app.py`)**: Select from sample videos in the project root, monitor live MJPEG density-map overlays (`/video_feed`), track real-time crowd count & progress (`/status/<job_id>`), stop processing mid-run (`/stop`), and download the processed `.mp4`.
* **Standalone Inference Scripts**:
  * `predict.py` — Single-image crowd counting with transparent density heatmap export (`*_heatmap.png`).
  * `video_predict.py` — OpenCV live preview and annotated `.mp4` export with gamma-corrected (`^0.5`) `COLORMAP_JET` heatmaps.
  * `test_run.py` — Quick single-image inference sanity check.
* **Apple Silicon (MPS) & CPU Support**: Automatically runs on `mps` when available, falling back cleanly to `cpu`.

---

## Project Structure

```text
csrnet-crowd-counting/
├── app.py                  # Flask server, background inference thread, MJPEG stream & job API
├── model.py                # CSRNet PyTorch architecture (Python 3 compatible)
├── predict.py              # Single-image inference + transparent heatmap export
├── video_predict.py        # CLI video inference script
├── test_run.py             # Minimal image test script
├── templates/
│   └── index.html          # Dark-themed live processing web UI
├── crowd.mp4 / mall.mp4 / market.mp4 / street.mp4 / test.mp4  # Sample videos (720p/HD)
├── test_image.jpg / test2.jpg / test2_heatmap.png
├── requirements.txt
├── uploads/
└── outputs/
```

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Ahhsaaaaan/csrnet-crowd-counting.git
   cd csrnet-crowd-counting
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Download the pretrained weights (`weights.pth`)**
   Model weights (`weights.pth`, ~62 MB — ShanghaiTech Part A) are excluded from Git history and attached to the [**GitHub Release (`v1.0.0`)**](https://github.com/Ahhsaaaaan/csrnet-crowd-counting/releases/tag/v1.0.0):
   ```bash
   curl -L -o weights.pth https://github.com/Ahhsaaaaan/csrnet-crowd-counting/releases/download/v1.0.0/weights.pth
   ```
   *(Alternatively, you can download the original `PartAmodel_best.pth.tar` checkpoint linked from [leeyeehoo/CSRNet-pytorch](https://github.com/leeyeehoo/CSRNet-pytorch) and set `MODEL_PATH` accordingly.)*

4. **Run the web app**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:8080` in your browser, pick any included `.mp4` from the dropdown, and click **Start Processing**.

---

## Attribution & Citation

`model.py` and the pretrained ShanghaiTech Part A weights are adapted from [**leeyeehoo/CSRNet-pytorch**](https://github.com/leeyeehoo/CSRNet-pytorch) (with Python 3 compatibility fixes for `model.py`). All Flask server, video streaming, heatmap overlay, and UI code in this repo is custom application work.

If you use CSRNet, please cite the original CVPR 2018 paper:

```bibtex
@inproceedings{li2018csrnet,
  title={CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes},
  author={Li, Yuhong and Zhang, Xiaofan and Chen, Deming},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages={1091--1100},
  year={2018}
}
```

# YOLO All-in-One Vision & Edge Benchmarking App (YOLOv8 & YOLO11)

**M.Sc. Dissertation Project (2026)** — *Using Artificial Intelligence for Object Detection and Environmental Perception in Autonomous Vehicles*  
*M.Sc. in Advanced Systems in Automation & Information Technology — Transilvania University of Brașov*

An interactive, multi-task **Computer Vision & Edge-AI Evaluation Platform** built with **Python, Ultralytics (YOLOv8 & YOLO11), OpenCV, PyTorch, and Gradio**. Designed for autonomous driving perception research, the application unifies image/video/RTSP inference, custom dataset training, multi-format edge model export (**ONNX, OpenVINO, NCNN, MNN, TorchScript**), quantitative latency benchmarking, and structured result exports (**JSON / CSV**).

> **Defense Presentation:** [`docs/Prezentare_Disertatie_Babata.pptx`](docs/Prezentare_Disertatie_Babata.pptx)  
> **Raw Edge Benchmark Log:** [`docs/benchmarks.log`](docs/benchmarks.log)

---

## Visual Inference Results (Real Traffic Scenarios)

| Object Detection (Urban Traffic) | Instance Segmentation (Road Scene) |
| :---: | :---: |
| ![Traffic Object Detection](assets/results/traffic_detect_2.jpg) | ![Traffic Instance Segmentation](assets/results/traffic_segment_2.jpg) |

| Pedestrian & Vehicle Detection | Human Pose Estimation (Traffic) |
| :---: | :---: |
| ![Pedestrian Detection](assets/results/traffic_detect_1.jpg) | ![Human Pose Estimation](assets/results/traffic_pose_2.jpg) |

---

## Edge Runtime Benchmark Results (`YOLO11n` @ `640×640`, CPU)

Measured using the built-in benchmarking module on `coco8.yaml` (`imgsz=640`, CPU execution — full log in [`docs/benchmarks.log`](docs/benchmarks.log)):

| Export Format | Status | Model Size (MB) | mAP50-95 (B) | Inference Latency (ms/img) | Throughput (FPS) | Speedup vs. PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenVINO** | ✅ | 10.4 | 0.6082 | **77.86 ms** | **12.84 FPS** | **2.46× faster** |
| **ONNX** | ✅ | 10.2 | 0.6082 | 121.98 ms | 8.20 FPS | 1.57× faster |
| **MNN** | ✅ | 10.1 | 0.6082 | 124.50 ms | 8.03 FPS | 1.54× faster |
| **NCNN** | ✅ | 10.1 | 0.6082 | 178.97 ms | 5.59 FPS | 1.07× faster |
| **PyTorch** | ✅ | 5.4 | 0.6100 | 191.26 ms | 5.23 FPS | 1.00× (baseline) |
| **TorchScript** | ✅ | 10.5 | 0.6082 | 303.84 ms | 3.29 FPS | 0.63× |

> **Key Takeaway:** Exporting `YOLO11n` to **OpenVINO** reduced per-frame CPU inference latency from `191.26 ms` down to `77.86 ms` (**2.46× speedup**) with virtually zero degradation in detection accuracy (`0.6100 -> 0.6082 mAP50-95`).

---

## Application Features (6-Tab Gradio Workspace)

1. **Image Inference:** Supports **Detect, Segment, Pose, and Classify** across **YOLOv8 (`n/s/m`)** and **YOLO11 (`n/s/m`)** with interactive Confidence & IoU threshold sliders, model caching, and automatic **JSON / CSV / Metadata** export.
2. **Video Processing:** Frame-by-frame annotated MP4 pipeline tested on dynamic adverse-weather traffic videos.
3. **Live Stream (Webcam / RTSP / HTTP):** Multi-threaded background video worker supporting local cameras and network RTSP/HTTP feeds.
4. **Custom Model Training:** Upload `data.yaml`, configure epochs/resolution/batch size, and visualize 6-panel Matplotlib training metrics (Box/Cls/DFL losses, Precision, Recall, mAP50 & mAP50-95).
5. **Model Export & Benchmarking:** One-click export to **ONNX, TorchScript, OpenVINO, NCNN, TFLite, EdgeTPU, TF.js** and standardized latency/accuracy benchmarking.
6. **Results Management:** Timestamped run folders (`results/YYYY-MM-DD_HH-MM-SS/`), storage analytics, and selective cleanup.

---

## Repository Structure

```text
YOLO-All-in-one-App/
├── src/
│   └── app.py                                   # Complete 6-tab Gradio YOLOv8/YOLO11 application
├── assets/
│   └── results/                                 # Sample traffic detection, segmentation & pose outputs
├── docs/
│   ├── benchmarks.log                           # YOLO11n multi-runtime benchmark log
│   └── Prezentare_Disertatie_Babata.pptx        # M.Sc. Dissertation defense presentation
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python src/app.py
```

Open `http://localhost:7860` in your browser. Standard Ultralytics weights (`yolo11n.pt`, `yolov8n.pt`, etc.) download automatically on first inference.

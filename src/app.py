import cv2
import gradio as gr
import os
import shutil
import torch
from ultralytics import YOLO
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
import threading
import time
import glob
from pathlib import Path
import tempfile
import zipfile
from typing import List, Tuple, Optional

# Enhanced model dictionaries with YOLO11 support
TASK_MODEL_NAMES = {
    "Detect": {
        "YOLOv8n": "yolov8n.pt",
        "YOLOv8s": "yolov8s.pt", 
        "YOLOv8m": "yolov8m.pt",
        "YOLO11n": "yolo11n.pt",
        "YOLO11s": "yolo11s.pt",
        "YOLO11m": "yolo11m.pt",
        "TruffleYOLO": "truffle_v8_best1.pt"
    },
    "Segment": {
        "YOLOv8n-seg": "yolov8n-seg.pt",
        "YOLOv8s-seg": "yolov8s-seg.pt",
        "YOLO11n-seg": "yolo11n-seg.pt",
        "YOLO11s-seg": "yolo11s-seg.pt"
    },
    "Pose": {
        "YOLOv8n-pose": "yolov8n-pose.pt",
        "YOLOv8s-pose": "yolov8s-pose.pt",
        "YOLO11n-pose": "yolo11n-pose.pt",
        "YOLO11s-pose": "yolo11s-pose.pt"
    },
    "Classify": {
        "YOLOv8n-cls": "yolov8n-cls.pt",
        "YOLOv8s-cls": "yolov8s-cls.pt",
        "YOLO11n-cls": "yolo11n-cls.pt",
        "YOLO11s-cls": "yolo11s-cls.pt"
    }
}

# Global variables for live streaming
live_stream_active = False
current_stream_thread = None

def create_output_dir():
    """Create timestamped output directory"""
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", now)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def get_model_cache():
    """Initialize and cache models to avoid reloading"""
    if not hasattr(get_model_cache, 'cache'):
        get_model_cache.cache = {}
    return get_model_cache.cache

def load_model(model_name: str):
    """Load model with caching"""
    cache = get_model_cache()
    if model_name not in cache:
        try:
            cache[model_name] = YOLO(model_name)
        except Exception as e:
            raise Exception(f"Failed to load model {model_name}: {str(e)}")
    return cache[model_name]

def run_inference(task: str, model_name: str, image_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
    """Enhanced inference function with better error handling"""
    if not image_path:
        return None, "Please upload an image first"
    
    try:
        output_dir = create_output_dir()
        model = load_model(model_name)
        
        # Run inference with confidence and IoU thresholds
        results = model(image_path, conf=conf_threshold, iou=iou_threshold, save=False)
        
        # Plot results
        plotted_img = results[0].plot()
        
        # Save plotted image
        plot_path = os.path.join(output_dir, "result.jpg")
        cv2.imwrite(plot_path, plotted_img)
        
        # Save metadata
        save_metadata(output_dir, task, image_path, model_name, conf_threshold, iou_threshold)
        
        # Export results in various formats
        try:
            # JSON export
            json_path = os.path.join(output_dir, "results.json")
            export_results_json(results[0], json_path)
            
            # CSV export  
            csv_path = os.path.join(output_dir, "results.csv")
            export_results_csv(results[0], csv_path)
            
        except Exception as e:
            print(f"Warning: Could not export results: {e}")
        
        return plot_path, output_dir
        
    except Exception as e:
        return None, f"Error during inference: {str(e)}"

def process_video(task: str, model_name: str, video_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
    """Fixed video processing function"""
    if not video_path:
        return None, "Please upload a video first"
    
    try:
        output_dir = create_output_dir()
        model = load_model(model_name)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, f"Could not open video: {video_path}"
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_path = os.path.join(output_dir, f"output_{task.lower()}.mp4")
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model.predict(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
            
            # Plot results on frame
            annotated_frame = results[0].plot()
            
            # Write frame
            out.write(annotated_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:  # Progress update every 30 frames
                print(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        out.release()
        
        # Save metadata
        save_metadata(output_dir, task, video_path, model_name, conf_threshold, iou_threshold)
        
        return out_path, output_dir
        
    except Exception as e:
        return None, f"Error processing video: {str(e)}"

def process_live_stream(source: str, task: str, model_name: str, conf_threshold: float = 0.25):
    """Fixed live stream processing"""
    global live_stream_active, current_stream_thread
    
    def stream_worker():
        try:
            model = load_model(model_name)
            
            # Handle different source types
            if source.isdigit():
                cap = cv2.VideoCapture(int(source))
            elif source.startswith(('http://', 'https://', 'rtsp://', 'rtmp://')):
                cap = cv2.VideoCapture(source)
            else:
                cap = cv2.VideoCapture(source)
            
            if not cap.isOpened():
                print(f"Error: Could not open source {source}")
                return
            
            while live_stream_active:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run inference
                results = model.predict(frame, conf=conf_threshold, verbose=False)
                
                # Plot results
                annotated_frame = results[0].plot()
                
                # Display frame
                cv2.imshow(f"YOLO {task} - Live Stream", annotated_frame)
                
                # Break on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
            
        except Exception as e:
            print(f"Stream error: {e}")
    
    # Stop any existing stream
    stop_live_stream()
    
    # Start new stream
    live_stream_active = True
    current_stream_thread = threading.Thread(target=stream_worker)
    current_stream_thread.daemon = True
    current_stream_thread.start()
    
    return "Live stream started! Press 'q' in the video window to stop."

def stop_live_stream():
    """Stop live stream"""
    global live_stream_active, current_stream_thread
    
    live_stream_active = False
    if current_stream_thread and current_stream_thread.is_alive():
        current_stream_thread.join(timeout=2)
    cv2.destroyAllWindows()
    
    return "Live stream stopped."

def train_model(data_yaml_path: str, epochs: int, model_name: str = 'yolo11n.pt', device=0, img_size: int = 640, batch_size: int = 16):
    """Enhanced training function"""
    if not data_yaml_path:
        return None, "Please upload a data.yaml file"
    
    try:
        output_dir = create_output_dir()
        model = YOLO(model_name)
        
        # Start training
        results = model.train(
            data=data_yaml_path,
            epochs=int(epochs),
            imgsz=img_size,
            batch=batch_size,
            save=True,
            project="results",
            name=os.path.basename(output_dir),
            plots=True
        )
        
        return output_dir, f"Training completed! Results saved to: {output_dir}"
        
    except Exception as e:
        return None, f"Training failed: {str(e)}"

def plot_training_metrics(results_folder: str):
    """Enhanced metrics plotting"""
    try:
        results_file = os.path.join(results_folder, "results.csv")
        if not os.path.exists(results_file):
            return None
        
        df = pd.read_csv(results_file)
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Training Metrics', fontsize=16)
        
        # Plot different metrics
        metrics_to_plot = [
            ('train/box_loss', 'val/box_loss', 'Box Loss'),
            ('train/cls_loss', 'val/cls_loss', 'Classification Loss'),
            ('train/dfl_loss', 'val/dfl_loss', 'DFL Loss'),
            ('metrics/precision(B)', None, 'Precision'),
            ('metrics/recall(B)', None, 'Recall'),
            ('metrics/mAP50(B)', 'metrics/mAP50-95(B)', 'mAP')
        ]
        
        for i, (train_col, val_col, title) in enumerate(metrics_to_plot):
            ax = axes[i // 3, i % 3]
            
            if train_col in df.columns:
                ax.plot(df[train_col], label=f'Train {title}', color='blue')
            if val_col and val_col in df.columns:
                ax.plot(df[val_col], label=f'Val {title}', color='orange')
            elif val_col is None and train_col in df.columns:
                ax.plot(df[train_col], label=title, color='green')
            
            ax.set_title(title)
            ax.legend()
            ax.grid(True)
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        print(f"Error plotting metrics: {e}")
        return None

def benchmark_model(model_name: str, data_yaml: str = 'coco8.yaml', img_size: int = 640):
    """Benchmark model performance"""
    try:
        from ultralytics.utils.benchmarks import benchmark
        
        results = benchmark(
            model=model_name,
            data=data_yaml,
            imgsz=img_size,
            half=False,
            device='cpu'  # Use CPU for compatibility
        )
        
        return f"Benchmark completed for {model_name}"
        
    except Exception as e:
        return f"Benchmark failed: {str(e)}"

def export_model(model_path: str, export_format: str, half_precision: bool = False, dynamic: bool = False):
    """Export model to different formats"""
    try:
        model = YOLO(model_path)
        
        export_path = model.export(
            format=export_format,
            half=half_precision,
            dynamic=dynamic,
            optimize=True
        )
        
        return export_path, f"Model exported successfully to {export_format} format"
        
    except Exception as e:
        return None, f"Export failed: {str(e)}"

def save_metadata(save_dir: str, task: str, source_path: str, model_name: str, conf: float = None, iou: float = None):
    """Save detailed metadata"""
    metadata = {
        "task": task,
        "model": model_name,
        "source": source_path,
        "timestamp": datetime.now().isoformat(),
        "confidence_threshold": conf,
        "iou_threshold": iou,
        "ultralytics_version": "8.0.0+"  # Placeholder
    }
    
    metadata_path = os.path.join(save_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

def export_results_json(result, json_path: str):
    """Export results to JSON format"""
    data = {
        "predictions": [],
        "statistics": {
            "total_detections": len(result.boxes) if result.boxes is not None else 0,
            "image_shape": result.orig_shape if hasattr(result, 'orig_shape') else None
        }
    }
    
    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            pred = {
                "id": i,
                "class_id": int(box.cls.item()) if box.cls is not None else None,
                "class_name": result.names[int(box.cls.item())] if box.cls is not None and result.names else None,
                "confidence": float(box.conf.item()) if box.conf is not None else None,
                "bbox": box.xyxy.tolist()[0] if box.xyxy is not None else None
            }
            data["predictions"].append(pred)
    
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)

def export_results_csv(result, csv_path: str):
    """Export results to CSV format"""
    data = []
    
    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            row = {
                "id": i,
                "class_id": int(box.cls.item()) if box.cls is not None else None,
                "class_name": result.names[int(box.cls.item())] if box.cls is not None and result.names else None,
                "confidence": float(box.conf.item()) if box.conf is not None else None,
                "x1": float(box.xyxy[0][0].item()) if box.xyxy is not None else None,
                "y1": float(box.xyxy[0][1].item()) if box.xyxy is not None else None,
                "x2": float(box.xyxy[0][2].item()) if box.xyxy is not None else None,
                "y2": float(box.xyxy[0][3].item()) if box.xyxy is not None else None,
            }
            data.append(row)
    
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)

def get_results_list():
    """Get list of all result folders"""
    results_dir = "results"
    if not os.path.exists(results_dir):
        return []
    
    folders = []
    for item in os.listdir(results_dir):
        item_path = os.path.join(results_dir, item)
        if os.path.isdir(item_path):
            # Get folder info
            size = get_folder_size(item_path)
            folders.append({
                "name": item,
                "path": item_path,
                "size": size,
                "created": datetime.fromtimestamp(os.path.getctime(item_path)).strftime("%Y-%m-%d %H:%M:%S")
            })
    
    return sorted(folders, key=lambda x: x["created"], reverse=True)

def get_folder_size(folder_path: str) -> str:
    """Get human readable folder size"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)
    
    # Convert to human readable format
    for unit in ['B', 'KB', 'MB', 'GB']:
        if total_size < 1024.0:
            return f"{total_size:.1f} {unit}"
        total_size /= 1024.0
    return f"{total_size:.1f} TB"

def delete_results(selected_folders: List[str]):
    """Delete selected result folders"""
    if not selected_folders:
        return "No folders selected for deletion"
    
    deleted_count = 0
    errors = []
    
    for folder_name in selected_folders:
        folder_path = os.path.join("results", folder_name)
        if os.path.exists(folder_path):
            try:
                shutil.rmtree(folder_path)
                deleted_count += 1
            except Exception as e:
                errors.append(f"Error deleting {folder_name}: {str(e)}")
        else:
            errors.append(f"Folder not found: {folder_name}")
    
    message = f"Successfully deleted {deleted_count} folders"
    if errors:
        message += f"\nErrors: {'; '.join(errors)}"
    
    return message

def format_results_for_display():
    """Format results for display in Gradio"""
    folders = get_results_list()
    if not folders:
        return "No results found"
    
    display_text = "## Stored Results\n\n"
    for folder in folders:
        display_text += f"**{folder['name']}**\n"
        display_text += f"- Created: {folder['created']}\n"
        display_text += f"- Size: {folder['size']}\n"
        display_text += f"- Path: {folder['path']}\n\n"
    
    return display_text

# Create Gradio interface
def create_gradio_interface():
    with gr.Blocks(title="Enhanced YOLOv8-11 Application", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🚀 Enhanced YOLOv8-11 All-in-One Application")
        gr.Markdown("Advanced computer vision application with YOLOv8 and YOLO11 models for autonomous driving research")
        
        with gr.Tab("🔍 Image Inference"):
            with gr.Row():
                with gr.Column():
                    task_dropdown = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES.keys()),
                        value="Detect",
                        label="Select Task"
                    )
                    model_dropdown = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES["Detect"].keys()),
                        value="YOLO11n",
                        label="Select Model"
                    )
                    image_input = gr.Image(type="filepath", label="Upload Image")
                    
                    with gr.Row():
                        conf_slider = gr.Slider(0.1, 1.0, 0.25, step=0.05, label="Confidence Threshold")
                        iou_slider = gr.Slider(0.1, 1.0, 0.45, step=0.05, label="IoU Threshold")
                    
                    predict_btn = gr.Button("🔍 Run Inference", variant="primary")
                
                with gr.Column():
                    output_image = gr.Image(label="Results")
                    output_info = gr.Textbox(label="Output Info", lines=3)
            
            # Update model dropdown based on task selection
            task_dropdown.change(
                fn=lambda task: gr.Dropdown(choices=list(TASK_MODEL_NAMES[task].keys()), value=list(TASK_MODEL_NAMES[task].keys())[0]),
                inputs=task_dropdown,
                outputs=model_dropdown
            )
            
            predict_btn.click(
                fn=lambda task, model_key, img, conf, iou: run_inference(task, TASK_MODEL_NAMES[task][model_key], img, conf, iou),
                inputs=[task_dropdown, model_dropdown, image_input, conf_slider, iou_slider],
                outputs=[output_image, output_info]
            )
        
        with gr.Tab("🎥 Video Processing"):
            with gr.Row():
                with gr.Column():
                    video_task = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES.keys()),
                        value="Detect",
                        label="Select Task"
                    )
                    video_model = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES["Detect"].keys()),
                        value="YOLO11n",
                        label="Select Model"
                    )
                    video_input = gr.Video(label="Upload Video")
                    
                    with gr.Row():
                        video_conf = gr.Slider(0.1, 1.0, 0.25, step=0.05, label="Confidence")
                        video_iou = gr.Slider(0.1, 1.0, 0.45, step=0.05, label="IoU")
                    
                    process_video_btn = gr.Button("🎬 Process Video", variant="primary")
                
                with gr.Column():
                    output_video = gr.Video(label="Processed Video")
                    video_output_info = gr.Textbox(label="Processing Info", lines=3)
            
            video_task.change(
                fn=lambda task: gr.Dropdown(choices=list(TASK_MODEL_NAMES[task].keys()), value=list(TASK_MODEL_NAMES[task].keys())[0]),
                inputs=video_task,
                outputs=video_model
            )
            
            process_video_btn.click(
                fn=lambda task, model_key, video, conf, iou: process_video(task, TASK_MODEL_NAMES[task][model_key], video, conf, iou),
                inputs=[video_task, video_model, video_input, video_conf, video_iou],
                outputs=[output_video, video_output_info]
            )
        
        with gr.Tab("📹 Live Stream"):
            with gr.Row():
                with gr.Column():
                    stream_task = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES.keys()),
                        value="Detect",
                        label="Select Task"
                    )
                    stream_model = gr.Dropdown(
                        choices=list(TASK_MODEL_NAMES["Detect"].keys()),
                        value="YOLO11n",
                        label="Select Model"
                    )
                    stream_source = gr.Textbox(
                        label="Stream Source",
                        placeholder="0 for webcam, or enter RTSP/HTTP URL",
                        value="0"
                    )
                    stream_conf = gr.Slider(0.1, 1.0, 0.25, step=0.05, label="Confidence")
                    
                    with gr.Row():
                        start_stream_btn = gr.Button("📹 Start Stream", variant="primary")
                        stop_stream_btn = gr.Button("⏹️ Stop Stream", variant="secondary")
                
                with gr.Column():
                    stream_status = gr.Textbox(label="Stream Status", lines=3)
                    gr.Markdown("**Note:** Live stream will open in a separate OpenCV window. Press 'q' to quit.")
            
            stream_task.change(
                fn=lambda task: gr.Dropdown(choices=list(TASK_MODEL_NAMES[task].keys()), value=list(TASK_MODEL_NAMES[task].keys())[0]),
                inputs=stream_task,
                outputs=stream_model
            )
            
            start_stream_btn.click(
                fn=lambda source, task, model_key, conf: process_live_stream(source, task, TASK_MODEL_NAMES[task][model_key], conf),
                inputs=[stream_source, stream_task, stream_model, stream_conf],
                outputs=stream_status
            )
            
            stop_stream_btn.click(
                fn=stop_live_stream,
                outputs=stream_status
            )
        
        with gr.Tab("🎯 Training"):
            with gr.Row():
                with gr.Column():
                    train_data = gr.File(label="Upload data.yaml", file_types=[".yaml", ".yml"])
                    train_model_select = gr.Dropdown(
                        choices=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
                        value="yolo11n.pt",
                        label="Base Model"
                    )
                    train_epochs = gr.Number(label="Epochs", value=10, minimum=1, maximum=1000)
                    train_img_size = gr.Number(label="Image Size", value=640, minimum=320, maximum=1280)
                    train_batch = gr.Number(label="Batch Size", value=16, minimum=1, maximum=64)
                    
                    train_btn = gr.Button("🚀 Start Training", variant="primary")
                
                with gr.Column():
                    training_output = gr.Textbox(label="Training Output", lines=5)
                    training_plot = gr.Plot(label="Training Metrics")
            
            train_btn.click(
                fn=lambda data, epochs, model, img_size, batch: train_model(data.name if data else None, epochs, model, img_size, batch),
                inputs=[train_data, train_epochs, train_model_select, train_img_size, train_batch],
                outputs=[training_output, training_output]
            )
        
        with gr.Tab("📊 Model Export & Benchmark"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Model Export")
                    export_model_path = gr.Textbox(label="Model Path", placeholder="path/to/model.pt")
                    export_format = gr.Dropdown(
                        choices=["onnx", "torchscript", "tflite", "edgetpu", "tfjs", "paddle", "ncnn"],
                        value="onnx",
                        label="Export Format"
                    )
                    export_half = gr.Checkbox(label="Half Precision", value=False)
                    export_dynamic = gr.Checkbox(label="Dynamic Input Size", value=False)
                    export_btn = gr.Button("📤 Export Model")
                
                with gr.Column():
                    gr.Markdown("### Benchmark")
                    benchmark_model_select = gr.Dropdown(
                        choices=["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"],
                        value="yolo11n.pt",
                        label="Model to Benchmark"
                    )
                    benchmark_btn = gr.Button("📊 Run Benchmark")
                    
                    export_output = gr.Textbox(label="Export/Benchmark Results", lines=8)
            
            export_btn.click(
                fn=export_model,
                inputs=[export_model_path, export_format, export_half, export_dynamic],
                outputs=[export_output, export_output]
            )
            
            benchmark_btn.click(
                fn=benchmark_model,
                inputs=[benchmark_model_select],
                outputs=export_output
            )
        
        with gr.Tab("🗂️ Results Management"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Stored Results")
                    refresh_btn = gr.Button("🔄 Refresh Results List")
                    results_display = gr.Markdown(value=format_results_for_display())
                    
                    gr.Markdown("### Delete Results")
                    delete_input = gr.Textbox(
                        label="Folder Names to Delete",
                        placeholder="Enter folder names separated by commas",
                        lines=2
                    )
                    delete_btn = gr.Button("🗑️ Delete Selected", variant="stop")
                    delete_output = gr.Textbox(label="Deletion Status", lines=3)
                
                with gr.Column():
                    gr.Markdown("### Storage Statistics")
                    storage_info = gr.Textbox(label="Storage Information", lines=8)
                    
                    gr.Markdown("### Quick Actions")
                    cleanup_btn = gr.Button("🧹 Clean Old Results (>7 days)", variant="secondary")
                    backup_btn = gr.Button("💾 Create Backup", variant="secondary")
            
            refresh_btn.click(
                fn=format_results_for_display,
                outputs=results_display
            )
            
            delete_btn.click(
                fn=lambda folders_str: delete_results([f.strip() for f in folders_str.split(",") if f.strip()]),
                inputs=delete_input,
                outputs=delete_output
            )
        
        return demo

def print_startup_message(port=7860):
    """Print a beautiful startup message with application info"""
    print("\n" + "="*80)
    print("🚀 ENHANCED YOLOv8-11 APPLICATION STARTED SUCCESSFULLY! 🚀")
    print("="*80)
    print(f"📱 Application Name: Enhanced YOLOv8-11 All-in-One App")
    print(f"🎯 Purpose: Autonomous Driving Research & Computer Vision")
    print(f"🔗 Local URL: http://localhost:{port}")
    print(f"🌐 Network URL: http://0.0.0.0:{port}")
    print("="*80)
    print("✅ FEATURES AVAILABLE:")
    print("   🔍 Image Inference (YOLOv8 & YOLO11)")
    print("   🎥 Video Processing (Fixed & Enhanced)")
    print("   📹 Live Camera Stream (Working)")
    print("   🎯 Custom Model Training")
    print("   📊 Model Export & Benchmarking")
    print("   🗂️ Results Management System")
    print("="*80)
    print("💡 SUPPORTED MODELS:")
    print("   • YOLO11n, YOLO11s, YOLO11m (Latest)")
    print("   • YOLOv8n, YOLOv8s, YOLOv8m (Stable)")
    print("   • Detection, Segmentation, Pose, Classification")
    print("="*80)
    print("🎮 USAGE INSTRUCTIONS:")
    print("   1. Open the URL above in your web browser")
    print("   2. Select your desired task and model")
    print("   3. Upload images/videos or use live camera")
    print("   4. Adjust confidence and IoU thresholds")
    print("   5. For live stream: Press 'q' in OpenCV window to stop")
    print("="*80)
    print("📁 RESULTS: All outputs saved in 'results/' folder")
    print("🛑 TO STOP: Press Ctrl+C in this terminal")
    print("="*80)
    print("✨ Ready for Autonomous Driving Research! ✨")
    print("="*80 + "\n")

def create_results_directory():
    """Ensure results directory exists"""
    os.makedirs("results", exist_ok=True)
    print("📁 Results directory created/verified: ./results/")

if __name__ == "__main__":
    # Create necessary directories
    create_results_directory()
    
    # Print startup message
    print_startup_message()
    
    # Create and launch the application
    demo = create_gradio_interface()
    
    # Launch with custom settings
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,       # Default port
        share=False,            # Set to True if you want public sharing
        debug=True,             # Enable debug mode
        show_error=True,        # Show detailed errors
        inbrowser=True,         # Auto-open in browser
        favicon_path=None,      # You can add a custom favicon
        app_kwargs={
            "docs_url": "/docs",
            "redoc_url": "/redoc"
        }
    )
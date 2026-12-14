from flask import Flask, render_template, request, jsonify, send_file, Response
import os
import torch
from model import CSRNet
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import threading
import time
import base64
import glob

app = Flask(__name__)
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['VIDEO_EXTENSIONS'] = ('.mp4', '.avi', '.mov', '.mkv')

# Create necessary folders
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global dict to track processing status
processing_status = {}
current_frame = None
frame_lock = threading.Lock()
stop_processing = False

MODEL_PATH = 'weights.pth'

def load_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CSRNet().to(device)
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.eval()
    return model, device

def process_video(video_path, output_path, job_id):
    """Process video with CSRNet model and stream frames"""
    global current_frame, stop_processing
    try:
        processing_status[job_id]['status'] = 'processing'
        processing_status[job_id]['progress'] = 0
        stop_processing = False
        
        model, device = load_model()
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            processing_status[job_id]['status'] = 'error'
            processing_status[job_id]['message'] = 'Could not open video file'
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        frame_count = 0
        # Process every Nth frame for inference (skip frames for speed)
        inference_interval = max(1, fps // 10)  # Run inference ~10 times per second
        last_count = 0
        last_heatmap = None
        
        while cap.isOpened() and not stop_processing:
            ret, frame = cap.read()
            if not ret:
                break

            # Only run inference on certain frames
            should_run_inference = (frame_count % inference_interval == 0)
            
            if should_run_inference:
                # Preprocess
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                img_tensor = transform(pil_img).unsqueeze(0).to(device)

                # Inference
                with torch.no_grad():
                    output = model(img_tensor)
                    
                density_map = output.detach().cpu().numpy()[0][0]
                last_count = int(density_map.sum())

                # Visualization
                max_val = density_map.max()
                if max_val <= 0:
                    max_val = 1 
                
                norm_density = density_map / max_val
                norm_density = np.power(norm_density, 0.5)
                norm_density = (norm_density * 255).astype(np.uint8)
                
                last_heatmap = cv2.applyColorMap(norm_density, cv2.COLORMAP_JET)
                last_heatmap = cv2.resize(last_heatmap, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

            # Use last computed heatmap if we didn't run inference this frame
            if last_heatmap is not None:
                # Overlay
                combined = cv2.addWeighted(frame, 0.6, last_heatmap, 0.4, 0)

                # Add text
                cv2.rectangle(combined, (10, 10), (250, 60), (0, 0, 0), -1)
                cv2.putText(combined, f"Count: {last_count}", (20, 45), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                combined = frame.copy()
            
            # Update current frame for live streaming (only every few frames)
            if frame_count % 2 == 0:  # Update stream every 2nd frame
                with frame_lock:
                    _, buffer = cv2.imencode('.jpg', combined, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    current_frame = buffer.tobytes()
            
            out.write(combined)
            
            frame_count += 1
            progress = int((frame_count / total_frames) * 100)
            processing_status[job_id]['progress'] = progress
            processing_status[job_id]['current_count'] = last_count

        cap.release()
        out.release()
        
        if stop_processing:
            processing_status[job_id]['status'] = 'stopped'
            processing_status[job_id]['message'] = 'Processing stopped by user'
            # Clear the current frame
            with frame_lock:
                current_frame = None
        else:
            processing_status[job_id]['status'] = 'completed'
            processing_status[job_id]['progress'] = 100
            processing_status[job_id]['output_file'] = os.path.basename(output_path)
        
    except Exception as e:
        processing_status[job_id]['status'] = 'error'
        processing_status[job_id]['message'] = str(e)
        with frame_lock:
            current_frame = None

@app.route('/')
def index():
    # Get list of video files in root directory
    video_files = []
    for ext in app.config['VIDEO_EXTENSIONS']:
        video_files.extend([os.path.basename(f) for f in glob.glob(f'*{ext}')])
    return render_template('index.html', videos=video_files)

@app.route('/process', methods=['POST'])
def process():
    data = request.json
    video_name = data.get('video_name')
    
    if not video_name:
        return jsonify({'error': 'No video selected'}), 400
    
    video_path = os.path.join(os.getcwd(), video_name)
    
    if not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found'}), 404
    
    # Generate unique ID for this job
    job_id = f"{int(time.time())}_{video_name}"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{job_id}_processed.mp4")
    
    # Initialize status
    processing_status[job_id] = {
        'status': 'queued',
        'progress': 0,
        'output_file': None,
        'current_count': 0
    }
    
    # Start processing in background thread
    thread = threading.Thread(target=process_video, args=(video_path, output_path, job_id))
    thread.start()
    
    return jsonify({'job_id': job_id}), 200

def generate_frames():
    """Generator function for video streaming"""
    global current_frame
    while True:
        with frame_lock:
            if current_frame is not None:
                frame = current_frame
            else:
                # Send a blank frame if no processing is happening
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting for video...", (150, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                _, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.016)  # ~60 FPS stream

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop', methods=['POST'])
def stop():
    """Stop the current processing"""
    global stop_processing, current_frame
    stop_processing = True
    
    # Clear current frame
    with frame_lock:
        current_frame = None
    
    return jsonify({'status': 'stopping'}), 200

@app.route('/status/<job_id>')
def check_status(job_id):
    if job_id not in processing_status:
        return jsonify({'error': 'Job not found'}), 404
    
    return jsonify(processing_status[job_id])

@app.route('/download/<filename>')
def download_file(filename):
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

@app.route('/video/<filename>')
def serve_video(filename):
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(file_path):
        return send_file(file_path, mimetype='video/mp4')
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)

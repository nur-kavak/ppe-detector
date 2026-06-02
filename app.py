import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
from detector import PPEDetector

# Page config must be the first Streamlit command
st.set_page_config(page_title="PPE Detector", page_icon="🦺", layout="wide")

# Modern and attractive UI styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #ff6b6b;
        transform: scale(1.05);
    }
    </style>
""", unsafe_allow_html=True)

st.title("Real-Time Safety Gear (PPE) Detector 🦺")
st.markdown("""
    Welcome to the PPE Detector. This application uses an optimized **YOLOv8** model 
    accelerated by Apple's **Metal Performance Shaders (MPS)** to detect safety equipment 
    in real-time video streams and images.
""")

import urllib.request
import os

def download_file(url, dest_path):
    if not os.path.exists(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with st.spinner(f"Downloading {os.path.basename(dest_path)} (this only happens once)..."):
            urllib.request.urlretrieve(url, dest_path)

@st.cache_resource
def setup_assets():
    # Download model
    download_file("https://huggingface.co/Hexmon/vyra-yolo-ppe-detection/resolve/main/best.pt", "models/vyra_ppe.pt")
    # Download samples
    download_file("https://images.unsplash.com/photo-1504307651254-35680f356dfd?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80", "samples/test_ppe1.jpg")
    download_file("https://images.unsplash.com/photo-1589939705384-5185137a7f0f?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80", "samples/test_ppe2.jpg")

# Ensure assets are downloaded before loading the detector
setup_assets()

@st.cache_resource
def load_detector():
    # Load the specialized PPE model downloaded from HuggingFace
    return PPEDetector('models/vyra_ppe.pt')

try:
    detector = load_detector()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.sidebar.info("💡 **Sample Images Available!**\nYou can test the app using the auto-downloaded files in your `samples/` folder (`test_ppe1.jpg` and `test_ppe2.jpg`).")

st.sidebar.header("Configuration")
source_type = st.sidebar.radio("Select Input Source", ["Image", "Video"])
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.05, 0.05)

if source_type == "Image":
    st.subheader("Upload an Image")
    uploaded_file = st.file_uploader("Choose an image file...", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        image = Image.open(uploaded_file)
        # Convert to numpy array
        frame = np.array(image)
        
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
            
        with st.spinner("Running Inference..."):
            # Convert RGB (PIL) to BGR (OpenCV)
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Process frame
            annotated_frame = detector.process_frame(bgr_frame, conf_threshold=conf_threshold)
            
            # Convert BGR back to RGB for Streamlit
            rgb_annotated = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
        with col2:
            st.image(rgb_annotated, caption="Processed Image", use_container_width=True)
            st.success("Detection complete!")

elif source_type == "Video":
    st.subheader("Upload a Video")
    uploaded_file = st.file_uploader("Choose a video file...", type=['mp4', 'avi', 'mov'])
    
    if uploaded_file is not None:
        import hashlib
        
        # Create a hash of the file to use as a unique identifier
        file_bytes = uploaded_file.read()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        
        # Create directory for processed videos
        output_dir = "processed_videos"
        os.makedirs(output_dir, exist_ok=True)
        
        output_filename = f"output_{file_hash}.mp4"
        output_path = os.path.join(output_dir, output_filename)
        
        # If the file hasn't been processed yet
        if not os.path.exists(output_path):
            # Save uploaded video to a temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(file_bytes)
            tfile.flush()
            
            st.info("Video uploaded. Processing will begin now...")
            
            # Start processing
            cap = cv2.VideoCapture(tfile.name)
            
            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_in = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps_in == 0 or np.isnan(fps_in):
                fps_in = 30
            
            # We use 'avc1' (H.264) codec which Streamlit/HTML5 natively supports for playback.
            # If your OpenCV doesn't support 'avc1', you could fallback to 'mp4v' but it might require ffmpeg conversion.
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frames_processed = 0
            
            # Fallback handling just in case VideoWriter fails to open
            if not out.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Process the frame
                annotated_frame = detector.process_frame(frame, conf_threshold=conf_threshold)
                out.write(annotated_frame)
                
                frames_processed += 1
                if total_frames > 0:
                    progress = min(frames_processed / total_frames, 1.0)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing frame {frames_processed}/{total_frames} ({int(progress*100)}%)")
            
            cap.release()
            out.release()
            tfile.close()
            
            progress_bar.empty()
            status_text.empty()
            
            try:
                os.unlink(tfile.name)
            except:
                pass
            
        else:
            st.success("Loaded cached processed video! Skipping re-processing.")
            
        # Display the output video
        st.markdown("### Processed Output")
        
        # Read the video bytes to serve it via st.video
        with open(output_path, 'rb') as f:
            video_bytes = f.read()
            
        # Display playable video
        st.video(video_bytes)
        
        # Provide a download button
        st.download_button(
            label="Download Processed Video",
            data=video_bytes,
            file_name=output_filename,
            mime="video/mp4"
        )

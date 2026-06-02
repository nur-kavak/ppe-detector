# Real-Time Safety Gear (PPE) Detector

A high-performance computer vision application that detects Personal Protective Equipment (PPE) in real-time. Built specifically to demonstrate optimized edge inference using Apple's Metal Performance Shaders (MPS) on M-series chips.

## Features
- **Real-Time Inference:** Processes video streams at high frame rates using the YOLOv8 architecture.
- **Hardware Accelerated:** Automatically leverages PyTorch's MPS backend on Apple Silicon (M1/M2/M3/M4) for massive speedups over standard CPU execution.
- **Interactive Web UI:** Built with Streamlit for a clean, accessible interface where users can upload images or video files.
- **Dynamic Confidence Tuning:** Adjust the detection confidence threshold on the fly via the sidebar.

## Tech Stack
- **Deep Learning Framework:** PyTorch & Ultralytics (YOLOv8)
- **Computer Vision:** OpenCV (`opencv-python-headless`)
- **Web Framework:** Streamlit
- **Language:** Python 3

## Installation

1. Clone the repository and navigate to the project directory:
   ```bash
   cd ppe-detector
   ```

2. Create a virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```
2. Open your web browser to `http://localhost:8501`.
3. Select either "Image" or "Video" mode from the sidebar.
4. Upload a test file.
5. Click "Start Processing" (for videos) to watch the hardware-accelerated real-time inference in action!

*(Note: The default model `yolov8n.pt` is a general-purpose model trained on the COCO dataset, which will detect people, cars, etc. To detect specific PPE like hardhats and high-vis vests, replace it with a custom-trained weights file.)*

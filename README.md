# Face Anonymizer — Real-Time Privacy Protection (Python)

A real-time webcam face anonymization system built with **Python, MediaPipe, and OpenCV**.  
This system was created to ensure that, in the event of a security breach, live CCTV footage does not expose employee identities. It is designed to operate reliably in real-world conditions, including moments where face detection may briefly fail.

## Features
- Real-time face detection (MediaPipe)
- **Irreversible** face anonymization (blur + grayscale + pixelation + noise)
- Tracking-based smoothing to reduce jitter
- Continues anonymizing during short detection dropouts
- Runs in real time on consumer hardware

## Demo

Short demonstration of real-time face anonymization with tracking-based recovery:

https://github.com/Olivers-L/face-anonymizer/blob/main/media/demo.mp4

## Dependencies
- Python 3.10  
- OpenCV  
- MediaPipe  
- NumPy  

```bash
pip install opencv-python mediapipe numpy

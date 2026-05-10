# Metro Exit Counter

This project is an AI-powered video analytics tool that counts the number of people exiting a metro station or similar environment using computer vision. It leverages the YOLO (You Only Look Once) object detection model to track and count people as they cross a defined exit region in a video. The output is a processed video with visual overlays showing tracked individuals, exit counts, and other statistics.

## Features
- Automatically detects and tracks people in video footage.
- Counts unique individuals as they exit through a specified region.
- Visualizes bounding boxes, motion trails, and density indicators.
- Outputs a compressed video with all overlays and statistics.
- Handles NumPy/PyTorch compatibility issues automatically.

## How to Fork and Run

1. **Fork the Repository**
   - Click the "Fork" button on the top right of the GitHub repository page to create your own copy.

2. **Clone Your Fork**
   - Use the following command to clone your forked repository:
     ```bash
     git clone https://github.com/<your-username>/metro-exit-counter.git
     cd metro-exit-counter
     ```

3. **Add Your Video File**
   - Place your input video (e.g., `input.mp4`) in the project folder. Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`.

4. **Run the Project**
   - Make sure you have Python 3.8 or newer installed.
   - Run the main script:
     ```bash
     python main.py
     ```
   - The script will automatically install required dependencies and handle NumPy compatibility.
   - The processed video will be saved as `output_compressed.mp4`.

## Relevant Wikipedia Links
- [YOLO (object detection)](https://en.wikipedia.org/wiki/You_Only_Look_Once)
- [Object detection](https://en.wikipedia.org/wiki/Object_detection)
- [Computer vision](https://en.wikipedia.org/wiki/Computer_vision)
- [OpenCV](https://en.wikipedia.org/wiki/OpenCV)
- [Python (programming language)](https://en.wikipedia.org/wiki/Python_(programming_language))

## dev/creator-tubakhxn
This project was created and maintained by **tubakhxn**.
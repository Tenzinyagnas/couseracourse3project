# Batch Image Processing (CPU + Optional GPU Sobel Filtering)

This project performs **batch image processing** on a dataset of aerial images.  

The program loads all images from an input directory, applies **grayscale + Sobel edge detection**, and saves the processed results.  
If CUDA-enabled OpenCV is available, the program attempts **GPU-based Sobel filtering**, otherwise it safely falls back to CPU processing.

---

## ✔ Features
- Processes all images in a directory (supports PNG, JPG, JPEG, TIFF).
- CPU Sobel edge detection (always runs).
- Optional GPU Sobel edge detection using `cv2.cuda` (runs only if CUDA is available).
- Detailed logging of:
  - Time per image
  - CPU vs GPU processing
  - Errors / fallbacks
  - Total runtime summary
- Saves processed images to an output folder.
- Includes robust error handling for missing images, grayscale images, 4-channel TIFFs, and CUDA failures.

## How to Run the Project

1. Install dependencies:
 pip install opencv-python numpy
2. Place all input images inside:
data/input/
3. Run the program from the project root:
 python src/main.py
4. After execution:
- Processed CPU images will appear in `data/output/`
- Processed GPU images (if CUDA is available) will also appear in `data/output/`
- The log file `run_log.txt` will record all processing details


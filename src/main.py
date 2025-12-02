import os
import cv2
import time
import numpy as np
import traceback

# -----------------------------
# PATHS
# -----------------------------
INPUT_DIR = "C:/Users/acer/Desktop/IIITD/7thSem/gpu_specialiazation/cudaprojectcourse3/data/input/aerials"
OUTPUT_DIR = "C:/Users/acer/Desktop/IIITD/7thSem/gpu_specialiazation/cudaprojectcourse3/data/output"
LOG_FILE = "C:/Users/acer/Desktop/IIITD/7thSem/gpu_specialiazation/cudaprojectcourse3/run_log.txt"

# Make sure output directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

# -----------------------------
# Utility: write to log file (UTF-8, defensive)
# -----------------------------
def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    # Try writing using UTF-8; if that fails, fall back to replacing unencodable chars
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        safe_line = line.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as f:
            f.write(safe_line + "\n")
    # Print to console (some consoles might not support all chars; that's fine)
    try:
        print(line)
    except Exception:
        # fallback printing a safe version
        print(line.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))

# -----------------------------
# CPU Sobel processing
# -----------------------------
def process_image_cpu(img):
    """Take a BGR image (numpy array), return processed sobel uint8 image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobel_x, sobel_y)

    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
    sobel = sobel.astype("uint8")
    return sobel

# -----------------------------
# GPU Sobel processing (using cv2.cuda) - best-effort
# -----------------------------
def process_image_gpu(img):
    """
    Attempt to run Sobel on GPU via cv2.cuda.
    Returns processed sobel uint8 image on success.
    Raises RuntimeError if CUDA path unavailable or any CUDA error occurs.
    """
    if not hasattr(cv2, "cuda"):
        raise RuntimeError("cv2.cuda module not available in this OpenCV build.")

    try:
        device_count = cv2.cuda.getCudaEnabledDeviceCount()
    except Exception as e:
        raise RuntimeError(f"cv2.cuda.getCudaEnabledDeviceCount() failed: {e}")

    if device_count == 0:
        raise RuntimeError("No CUDA-enabled devices found (getCudaEnabledDeviceCount == 0).")

    # Upload image to GPU
    gpu_img = cv2.cuda_GpuMat()
    gpu_img.upload(img)  # BGR on GPU

    # Convert to grayscale on GPU (if implemented); otherwise convert on CPU then upload
    try:
        gpu_gray = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2GRAY)
    except Exception:
        # Fallback: do grayscale on CPU, then upload
        gray_cpu = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gpu_gray = cv2.cuda_GpuMat()
        gpu_gray.upload(gray_cpu)

    # Use GPU Sobel (output CV_32F to keep precision)
    gpu_sobel_x = cv2.cuda.Sobel(gpu_gray, cv2.CV_32F, 1, 0, ksize=3)
    gpu_sobel_y = cv2.cuda.Sobel(gpu_gray, cv2.CV_32F, 0, 1, ksize=3)

    # Download gradients to CPU and compute magnitude here (robust fallback)
    sobel_x = gpu_sobel_x.download().astype(np.float32)
    sobel_y = gpu_sobel_y.download().astype(np.float32)

    sobel = np.hypot(sobel_x, sobel_y)  # element-wise sqrt(x^2 + y^2)

    # Normalize to 0-255 and convert to uint8
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
    sobel = sobel.astype("uint8")
    return sobel

# -----------------------------
# MAIN
# -----------------------------
def main():
    log("========== Batch Image Processing Started ==========")

    # -------------------------------------------------
    # CHECK 1: Input directory must exist
    # -------------------------------------------------
    if not os.path.exists(INPUT_DIR):
        log(f"[FATAL] Input directory does NOT exist: {INPUT_DIR}")
        return

    # -------------------------------------------------
    # CHECK 2: Directory must contain images (including TIFF)
    # -------------------------------------------------
    supported_ext = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
    all_files = os.listdir(INPUT_DIR)
    image_files = [f for f in all_files if f.lower().endswith(supported_ext)]

    if len(image_files) == 0:
        log(f"[FATAL] No images found in: {INPUT_DIR}")
        log(f"Accepted formats: {', '.join(supported_ext)}")
        return

    log(f"Total images found: {len(image_files)}")
    log("Processing...\n")

    # Totals for timing
    total_cpu_time = 0.0
    total_gpu_time = 0.0
    gpu_success_count = 0
    cpu_success_count = 0

    # Test GPU availability once and log
    gpu_available = False
    try:
        if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
            gpu_available = True
            log(f"[INFO] CUDA available. Device count: {cv2.cuda.getCudaEnabledDeviceCount()}")
        else:
            log("[INFO] CUDA not available or no CUDA devices found. GPU path will be skipped.")
    except Exception as e:
        log(f"[WARN] Error while checking CUDA availability: {e}")
        gpu_available = False

    start_all = time.time()

    for idx, filename in enumerate(image_files, start=1):
        input_path = os.path.join(INPUT_DIR, filename)
        # Read original image once (BGR)
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

        if img is None:
            log(f"[ERROR] Could not read image: {input_path}")
            continue

        # Ensure image is 3-channel BGR for consistent processing (if single-channel, convert to BGR)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # ---------- CPU processing ----------
        cpu_t0 = time.time()
        try:
            sobel_cpu = process_image_cpu(img)
            cpu_t1 = time.time()
            cpu_elapsed = cpu_t1 - cpu_t0
            total_cpu_time += cpu_elapsed
            cpu_success_count += 1

            cpu_out_name = "processed_cpu_" + filename
            cpu_out_path = os.path.join(OUTPUT_DIR, cpu_out_name)
            cv2.imwrite(cpu_out_path, sobel_cpu)

            log(f"{idx}/{len(image_files)} CPU processed -> {filename}  |  CPU time: {cpu_elapsed:.6f}s  | saved: {cpu_out_name}")
        except Exception as e:
            cpu_t1 = time.time()
            cpu_elapsed = cpu_t1 - cpu_t0
            log(f"{idx}/{len(image_files)} [ERROR] CPU processing failed for {filename}  |  time: {cpu_elapsed:.6f}s  |  error: {e}")
            try:
                log(traceback.format_exc())
            except Exception:
                # If logging traceback fails due to encoding, at least print it
                print(traceback.format_exc())
            # continue to GPU attempt (maybe GPU works)

        # ---------- GPU processing (if available) ----------
        if gpu_available:
            gpu_t0 = time.time()
            try:
                sobel_gpu = process_image_gpu(img)
                gpu_t1 = time.time()
                gpu_elapsed = gpu_t1 - gpu_t0
                total_gpu_time += gpu_elapsed
                gpu_success_count += 1

                gpu_out_name = "processed_gpu_" + filename
                gpu_out_path = os.path.join(OUTPUT_DIR, gpu_out_name)
                cv2.imwrite(gpu_out_path, sobel_gpu)

                log(f"{idx}/{len(image_files)} GPU processed -> {filename}  |  GPU time: {gpu_elapsed:.6f}s  | saved: {gpu_out_name}")
            except Exception as e:
                gpu_t1 = time.time()
                gpu_elapsed = gpu_t1 - gpu_t0
                log(f"{idx}/{len(image_files)} [WARN] GPU processing failed for {filename}  |  GPU time (attempt): {gpu_elapsed:.6f}s  |  error: {e}")
                try:
                    log(traceback.format_exc())
                except Exception:
                    print(traceback.format_exc())
        else:
            log(f"{idx}/{len(image_files)} GPU skipped -> {filename}  |  reason: CUDA not available")

    total_all = time.time() - start_all

    # Summary
    log("\n========== Processing Completed ==========")
    log(f"Images attempted: {len(image_files)}")
    log(f"CPU: successful = {cpu_success_count}, total CPU time = {total_cpu_time:.6f}s, avg = {(total_cpu_time / cpu_success_count) if cpu_success_count else 0:.6f}s")
    if gpu_available:
        log(f"GPU: successful = {gpu_success_count}, total GPU time = {total_gpu_time:.6f}s, avg = {(total_gpu_time / gpu_success_count) if gpu_success_count else 0:.6f}s")
    else:
        log("GPU: not used (CUDA not available).")
    log(f"Overall wall-clock time for entire run: {total_all:.6f}s")
    log(f"Output saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()



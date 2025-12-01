import cv2
import os
import numpy as np

def convert_to_edge_art(image_path, output_path):
    """
    Transforms a security footage frame into high-contrast edge art.
    
    Pipeline:
    1. Read & Grayscale
    2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    3. Gaussian Blur (5x5)
    4. Canny Edge Detection (50, 150)
    5. Dilation (2x2 kernel, 1 iteration)
    6. Save
    """
    try:
        # 1. Read & Grayscale
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 3. Gaussian Blur
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

        # 4. Canny Edge Detection
        edges = cv2.Canny(blurred, 50, 150)

        # 5. Dilation
        kernel = np.ones((2, 2), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # 6. Save
        # Ensure output directory exists (redundant if main.py handles it, but safe)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        success = cv2.imwrite(output_path, dilated)
        if not success:
             raise IOError(f"Failed to write image to {output_path}")

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        # We don't re-raise to prevent crashing the main thread pool, 
        # but main.py should ideally handle logging of failures.

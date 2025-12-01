import os
import time
import concurrent.futures
from pathlib import Path
from image_utils import convert_to_edge_art

# Configuration
DATASET_ROOT = os.path.expanduser("~/project/Dataset/UCF-CRIME/")
OUTPUT_ROOT = os.path.expanduser("~/project/Dataset/UCF-CRIME-PROCESSED/")
MAX_WORKERS = 8
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}

def process_file(file_path):
    """
    Process a single file: determine output path and call conversion function.
    """
    try:
        # Convert to Path object for easier manipulation
        src_path = Path(file_path)
        
        # Calculate relative path to mirror structure
        rel_path = src_path.relative_to(DATASET_ROOT)
        dest_path = Path(OUTPUT_ROOT) / rel_path
        
        # Create output directory if it doesn't exist
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Process image
        convert_to_edge_art(str(src_path), str(dest_path))
        return True
    except Exception as e:
        print(f"Failed to process {file_path}: {e}")
        return False

def main():
    start_time = time.time()
    print(f"Starting processing...")
    print(f"Input: {DATASET_ROOT}")
    print(f"Output: {OUTPUT_ROOT}")
    
    # 1. File Discovery
    files_to_process = []
    print("Scanning for files...")
    for root, _, files in os.walk(DATASET_ROOT):
        for file in files:
            if os.path.splitext(file)[1].lower() in IMAGE_EXTENSIONS:
                files_to_process.append(os.path.join(root, file))
    
    total_files = len(files_to_process)
    print(f"Found {total_files} images.")
    
    if total_files == 0:
        print("No images found. Exiting.")
        return

    # 2. Multithreaded Processing
    processed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        futures = {executor.submit(process_file, f): f for f in files_to_process}
        
        # Monitor progress
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            if future.result():
                processed_count += 1
            
            # Simple progress log every 100 files or 10%
            if (i + 1) % max(1, total_files // 10) == 0:
                elapsed = time.time() - start_time
                print(f"Progress: {i + 1}/{total_files} ({((i + 1) / total_files) * 100:.1f}%) - Elapsed: {elapsed:.2f}s")

    end_time = time.time()
    duration = end_time - start_time
    
    print("-" * 30)
    print(f"Processing Complete.")
    print(f"Total Files Found: {total_files}")
    print(f"Successfully Processed: {processed_count}")
    print(f"Total Time Taken: {duration:.2f} seconds")

if __name__ == "__main__":
    main()

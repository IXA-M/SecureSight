import os
import random

# CONFIG
FEATURES_DIR = "/home/secure-sight/project/SecureSight/features"
OUTPUT_DIR = "/home/secure-sight/project/SecureSight/splits"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Class Mapping (Sorted Alphabetically)
# We exclude 'Normal' from the sort first to put it at the end specific index if needed, 
# but alphabetical is standard.
classes = sorted([d for d in os.listdir(FEATURES_DIR) if os.path.isdir(os.path.join(FEATURES_DIR, d))])
# Ensure 'Normal' is in the list (it should be if the folder exists)
print(f"Classes found: {classes}")

# Create mapping: Abuse -> 0, Arson -> 1, ... Normal -> 13
class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

train_lines = []
test_lines = []

# Scan folders
for class_name in classes:
    class_dir = os.path.join(FEATURES_DIR, class_name)
    label = class_to_idx[class_name]
    
    files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
    
    if class_name == "Normal":
        # SPECIAL LOGIC FOR NORMAL CLASS
        for f in files:
            full_path = os.path.join(class_dir, f)
            if "Training_Normal" in f:
                train_lines.append(f"{full_path} {label}")
            elif "Testing_Normal" in f:
                test_lines.append(f"{full_path} {label}")
            else:
                # Fallback if naming is weird, put in test
                test_lines.append(f"{full_path} {label}")
    else:
        # STANDARD LOGIC FOR CRIME CLASSES (Random 80/20 Split)
        # We attach the full path so the dataloader is easy
        file_paths = [os.path.join(class_dir, f) for f in files]
        random.seed(42) # Fixed seed for reproducibility
        random.shuffle(file_paths)
        
        split_point = int(len(file_paths) * 0.8)
        
        for p in file_paths[:split_point]:
            train_lines.append(f"{p} {label}")
        for p in file_paths[split_point:]:
            test_lines.append(f"{p} {label}")

# Save to files
with open(os.path.join(OUTPUT_DIR, "train.txt"), "w") as f:
    f.write("\n".join(train_lines))

with open(os.path.join(OUTPUT_DIR, "test.txt"), "w") as f:
    f.write("\n".join(test_lines))

print(f"Done! Splits saved to {OUTPUT_DIR}")
print(f"Train samples: {len(train_lines)}")
print(f"Test samples: {len(test_lines)}")
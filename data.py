import os
import json
import ast
import re
import pandas as pd

# ============================================================
# YOUR ACTUAL DATASET LOCATION
# ============================================================

RAW_FOLDER = r"C:\Users\user\Desktop\Creation\python\python\final\jsonl\train"

# Where the output datasets will be saved
OUTPUT_FOLDER = r"C:\Users\user\Desktop\Creation\python\python\final\datasets"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CLEAN_FILE = os.path.join(
    OUTPUT_FOLDER,
    "clean_dataset.csv"
)

FEATURE_FILE = os.path.join(
    OUTPUT_FOLDER,
    "feature_dataset.csv"
)

print("Dataset folder:")
print(RAW_FOLDER)

print("\nOutput folder:")
print(OUTPUT_FOLDER)
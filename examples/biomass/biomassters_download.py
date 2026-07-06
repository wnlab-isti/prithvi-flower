import os
import argparse
from huggingface_hub import snapshot_download

EXPECTED_FILES = [
    ".gitattributes",
    "Data_specifications.png",
    "README.md",
    "The_BioMassters_-_features_metadata.csv.csv",
    "The_BioMassters_-_train_agbm_metadata.csv.csv",
    "biomassters_chip_tracker.csv",
    "test_agbm.tar",
    "test_features_splits.z01",
    "test_features_splits.z02",
    "test_features_splits.z03",
    "test_features_splits.z04",
    "test_features_splits.zip",
    "train_agbm.zip",
    "train_features.z01",
    "train_features.z02",
    "train_features.z03",
    "train_features.z04",
    "train_features.z05",
    "train_features.z06",
    "train_features.z07",
    "train_features.z08",
    "train_features.z09",
    "train_features.z10",
    "train_features.z11",
    "train_features.z12",
    "train_features.z13",
    "train_features.zip"
]

def check_files_exist(local_dir: str) -> bool:
    """Check if all expected files are already present in the local directory."""
    for file_name in EXPECTED_FILES:
        file_path = os.path.join(local_dir, file_name)
        if not os.path.exists(file_path):
            return False
    return True

def download_biomassters(local_dir: str):
    """
    Downloads the BioMassters dataset from Hugging Face.
    Dataset: https://huggingface.co/datasets/ibm-nasa-geospatial/BioMassters
    """
    if check_files_exist(local_dir):
        print(f"All expected files are already present in {local_dir}. Skipping download.")
        return

    print(f"Downloading ibm-nasa-geospatial/BioMassters to {local_dir}...")
    
    # Create directory if it doesn't exist
    os.makedirs(local_dir, exist_ok=True)
    
    # Download the dataset
    # We use snapshot_download to download all files in the repository
    snapshot_download(
        repo_id="ibm-nasa-geospatial/BioMassters",
        repo_type="dataset",
        local_dir=local_dir,
        max_workers=4
    )
    print(f"Download completed successfully! Files are saved in {local_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the BioMassters dataset from Hugging Face.")
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./data/BioMassters", 
        help="Local directory where the dataset will be saved."
    )
    
    args = parser.parse_args()
    download_biomassters(args.output_dir)

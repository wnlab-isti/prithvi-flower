import os
import argparse
from huggingface_hub import snapshot_download

def download_biomassters(local_dir: str):
    """
    Downloads the BioMassters dataset from Hugging Face.
    Dataset: https://huggingface.co/datasets/ibm-nasa-geospatial/BioMassters
    """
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

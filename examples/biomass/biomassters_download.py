import os
import argparse
import subprocess
import shutil
from huggingface_hub import snapshot_download


#sudo dnf install p7zip p7zip-plugins -y
#sudo yum install p7zip p7zip-plugins -y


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

def unzip_files(local_dir: str):
    """
    Unzips the downloaded files. Handles multi-part zips and tar files.
    """
    print(f"Extracting files in {local_dir}...")
    
    # Extract train_agbm.zip
    train_agbm_zip = os.path.join(local_dir, "train_agbm.zip")
    if os.path.exists(train_agbm_zip):
        print(f"Extracting {train_agbm_zip}...")
        subprocess.run(["unzip", "-o", train_agbm_zip, "-d", local_dir], check=True)
        
    # Extract test_agbm.tar
    test_agbm_tar = os.path.join(local_dir, "test_agbm.tar")
    if os.path.exists(test_agbm_tar):
        print(f"Extracting {test_agbm_tar}...")
        subprocess.run(["tar", "-xf", test_agbm_tar, "-C", local_dir], check=True)
        
    # Extract train_features.zip (multi-part)
    train_features_zip = os.path.join(local_dir, "train_features.zip")
    if os.path.exists(train_features_zip):
        print(f"Extracting {train_features_zip} (multi-part)...")
        # For multi-part zips, we can use 7z or standard unzip depending on the system
        # Trying 7z first as it handles multi-part zips better
        try:
            subprocess.run(["7z", "x", train_features_zip, f"-o{local_dir}"], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("7z failed or is not installed. Trying standard unzip with UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE...")
            env = os.environ.copy()
            env["UNZIP_DISABLE_ZIPBOMB_DETECTION"] = "TRUE"
            try:
                subprocess.run(["unzip", "-o", train_features_zip, "-d", local_dir], check=True, env=env)
            except subprocess.CalledProcessError:
                print("Warning: Both 7z and unzip failed. Multi-part zip extraction might have failed.")
                print("Please install p7zip (e.g., 'brew install p7zip' on Mac or 'apt-get install p7zip-full' on Ubuntu) and extract manually.")
        
        # Move extracted files to the correct directory
        extracted_train_features_dir = os.path.join(local_dir, "Volumes", "Samsung_T5", "BIOMASS", "BioMasster_Dataset", "v1", "DrivenData", "train_features")
        target_train_features_dir = os.path.join(local_dir, "train_features")
        
        if os.path.exists(extracted_train_features_dir):
            print(f"Moving extracted files to {target_train_features_dir}...")
            os.makedirs(target_train_features_dir, exist_ok=True)
            
            for item in os.listdir(extracted_train_features_dir):
                s = os.path.join(extracted_train_features_dir, item)
                d = os.path.join(target_train_features_dir, item)
                if os.path.exists(d):
                    if os.path.isdir(d):
                        shutil.rmtree(d)
                    else:
                        os.remove(d)
                shutil.move(s, d)
            
            # Clean up the empty Volumes directory
            volumes_dir = os.path.join(local_dir, "Volumes")
            if os.path.exists(volumes_dir):
                shutil.rmtree(volumes_dir)
                
    # Extract test_features_splits.zip (multi-part)
    test_features_zip = os.path.join(local_dir, "test_features_splits.zip")
    if os.path.exists(test_features_zip):
        print(f"Extracting {test_features_zip} (multi-part)...")
        try:
            subprocess.run(["7z", "x", test_features_zip, f"-o{local_dir}"], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("7z failed or is not installed. Trying standard unzip with UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE...")
            env = os.environ.copy()
            env["UNZIP_DISABLE_ZIPBOMB_DETECTION"] = "TRUE"
            try:
                subprocess.run(["unzip", "-o", test_features_zip, "-d", local_dir], check=True, env=env)
            except subprocess.CalledProcessError:
                print("Warning: Both 7z and unzip failed. Multi-part zip extraction might have failed.")
                
    print("Extraction process finished.")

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
    unzip_files(args.output_dir)

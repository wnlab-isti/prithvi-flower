import sys
import os
import random
import shutil
import math

def partition_data_set(dataset_folder, num_partitions, output_folder):
    print(f"dataset_folder={dataset_folder}, num_partitions={num_partitions}, output_folder={output_folder}")

    training_metadata_file = "training_data.txt"
    test_metadata_file = "validation_data.txt"

    # Open source training metadata txt file
    print(f"opening source metadata file name {training_metadata_file}")
    with open(os.path.join(dataset_folder, training_metadata_file), 'r') as file:
        train_lines = [line.strip() for line in file.readlines() if line.strip()]

    # Open source test metadata txt file
    print(f"opening source metadata file name {test_metadata_file}")
    with open(os.path.join(dataset_folder, test_metadata_file), 'r') as file:
        test_lines = [line.strip() for line in file.readlines() if line.strip()]

    # Shuffle data
    random.seed()
    random.shuffle(train_lines)
    random.shuffle(test_lines)

    # Calculate partition sizes
    def chunk_list(data, num):
        k, m = divmod(len(data), num)
        return [data[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num)]

    train_partitions = chunk_list(train_lines, num_partitions)
    test_partitions = chunk_list(test_lines, num_partitions)

    # Create partitions
    for i in range(num_partitions):
        partition_folder = os.path.join(output_folder, f"Node-{(i+1):02d}")
        if not os.path.exists(partition_folder):
            os.makedirs(partition_folder)

        print(f"Creating partition {i+1} in {partition_folder}")

        # --- Process Training Data ---
        current_train_lines = train_partitions[i]

        # Write training metadata
        with open(os.path.join(partition_folder, training_metadata_file), 'w') as file:
            for line in current_train_lines:
                file.write(line + '\n')

        # Create training chips folder
        target_train_folder = os.path.join(partition_folder, 'training_chips')
        if not os.path.exists(target_train_folder):
            os.mkdir(target_train_folder)

        source_train_folder = os.path.join(dataset_folder, 'training_chips')

        # Copy training files
        for chip_name in current_train_lines:
            files_to_copy = [chip_name + '_merged.tif', chip_name + '.mask.tif']
            for filename in files_to_copy:
                source_filename = os.path.join(source_train_folder, filename)
                target_filename = os.path.join(target_train_folder, filename)
                # print(f"Copying file {source_filename} to {target_filename}")
                if os.path.exists(source_filename):
                    shutil.copy(source_filename, target_filename)
                else:
                    print(f"Warning: Source file {source_filename} does not exist.")

        # --- Process Validation Data ---
        current_test_lines = test_partitions[i]

        # Write validation metadata
        with open(os.path.join(partition_folder, test_metadata_file), 'w') as file:
            for line in current_test_lines:
                file.write(line + '\n')

        # Create validation chips folder
        target_test_folder = os.path.join(partition_folder, 'validation_chips')
        if not os.path.exists(target_test_folder):
            os.mkdir(target_test_folder)

        source_test_folder = os.path.join(dataset_folder, 'validation_chips')

        # Copy validation files
        for chip_name in current_test_lines:
            files_to_copy = [chip_name + '_merged.tif', chip_name + '.mask.tif']
            for filename in files_to_copy:
                source_filename = os.path.join(source_test_folder, filename)
                target_filename = os.path.join(target_test_folder, filename)
                # print(f"Copying file {source_filename} to {target_filename}")
                if os.path.exists(source_filename):
                    shutil.copy(source_filename, target_filename)
                else:
                    print(f"Warning: Source file {source_filename} does not exist.")

        # Copy chips_df.csv file
        source_csv = os.path.join(dataset_folder, "chips_df.csv")
        target_csv = os.path.join(partition_folder, "chips_df.csv")
        if os.path.exists(source_csv):
            # print(f"Copying file {source_csv} to {target_csv}")
            shutil.copy(source_csv, target_csv)
        else:
            print(f"Warning: {source_csv} does not exist.")

if __name__ == "__main__":

    if len(sys.argv) != 4:
        print(f"Syntax: python3 {sys.argv[0]} <dataset_folder> <num_partitions> <output_folder>")
        exit()

    dataset_folder = sys.argv[1]
    num_partitions = int(sys.argv[2])
    output_folder = sys.argv[3]

    partition_data_set(dataset_folder, num_partitions, output_folder)

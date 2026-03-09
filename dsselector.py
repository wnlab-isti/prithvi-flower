import sys
import os
import random
import shutil


def select_data_set(dataset_folder, trainset_size, testset_size, output_folder):
    print(f"dataset_folder={dataset_folder}, trainset_size={trainset_size}, testset_size={testset_size},    output_folder={output_folder}")

    training_metadata_file = "training_data.txt"
    test_metadata_file = "validation_data.txt"

    # Open source training metadata txt file
    print(f"opening source metadata file name {training_metadata_file}")
    with open(os.path.join(dataset_folder, training_metadata_file), 'r') as file:
        train_lines = file.readlines()

    # Select training chips
    random.seed()
    train_selection_indexes = random.sample(range(0, len(train_lines)), trainset_size)

    # Open target training metadata txt file
    print(f"opening target metadata file name {training_metadata_file}")
    with open(os.path.join(output_folder, training_metadata_file), 'w') as file:
        for train_selection_index in train_selection_indexes:
            file.write(train_lines[train_selection_index])

    # Train chip filenames
    train_chip_names = [train_lines[train_selection_index].strip() for train_selection_index in train_selection_indexes]
    train_chip_filenames = [chip_name + '_merged.tif' for chip_name in train_chip_names] + [chip_name + '.mask.tif' for chip_name in
                                                                                            train_chip_names]
    print(f"chip filenames {train_chip_filenames}")

    # Trainset filenames
    source_train_folder = os.path.join(dataset_folder, 'training_chips')
    target_train_folder = os.path.join(output_folder, 'training_chips')
    os.mkdir(target_train_folder)

    # Copy trainset files to output folder
    for filename in train_chip_filenames:
        source_filename = os.path.join(source_train_folder, filename)
        target_filename = os.path.join(target_train_folder, filename)
        print(f"Copying file {source_filename} to {target_filename}")
        shutil.copy(source_filename, target_filename)

    # Open test metadata txt file
    print(f"opening source metadata file name {test_metadata_file}")
    with open(os.path.join(dataset_folder, test_metadata_file), 'r') as file:
        test_lines = file.readlines()

    # Select test chips
    test_selection_indexes = random.sample(range(0, len(test_lines)), testset_size)

    # Open target training metadata txt file
    print(f"opening target metadata file name {test_metadata_file}")
    with open(os.path.join(output_folder, test_metadata_file), 'w') as file:
        for test_selection_index in test_selection_indexes:
            file.write(test_lines[test_selection_index])

    # Test chip filenames
    test_chip_names = [test_lines[test_selection_index].strip() for test_selection_index in test_selection_indexes]
    test_chip_filenames = [chip_name + '_merged.tif' for chip_name in test_chip_names] + [chip_name + '.mask.tif' for chip_name in
                                                                                          test_chip_names]
    print(f"chip filenames {test_chip_filenames}")

    # Testset filenames
    source_test_folder = os.path.join(dataset_folder, 'validation_chips')
    target_test_folder = os.path.join(output_folder, 'validation_chips')
    os.mkdir(target_test_folder)

    # Copy testset files to output folder
    for filename in test_chip_filenames:
        source_filename = os.path.join(source_test_folder, filename)
        target_filename = os.path.join(target_test_folder, filename)
        print(f"Copying file {source_filename} to {target_filename}")
        shutil.copy(source_filename, target_filename)

    # Copy chips_df.csv file
    source_filename = os.path.join(dataset_folder, "chips_df.csv")
    target_filename = os.path.join(output_folder, "chips_df.csv")
    print(f"Copying file {source_filename} to {target_filename}")
    shutil.copy(source_filename, target_filename)


if __name__ == "__main__":

    if len(sys.argv) != 5:
        print(f"Syntax: python3 {sys.argv[0]} <dataset_folder> <trainset_size> <testset_size> <output_folder>")
        exit()

    dataset_folder = sys.argv[1]
    trainset_size = sys.argv[2]
    testset_size = sys.argv[3]
    output_folder = sys.argv[4]

    select_data_set(dataset_folder, int(trainset_size), int(testset_size), output_folder)

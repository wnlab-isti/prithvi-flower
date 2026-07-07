import random
import sys
import pandas as pd
import os

Metadata_filename = "The_BioMassters_-_features_metadata.csv.csv"


def split_df(df, num_partitions):
    unique_ids = df['chip_id'].unique()

    random.seed()
    random.shuffle(unique_ids)

    # Calculate partition sizes
    def chunk_list(data, num):
        k, m = divmod(len(data), num)
        return [data[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num)]

    partitions = chunk_list(unique_ids, num_partitions)

    return partitions


def partition_data_set(dataset_folder, num_partitions, output_folder):
    df = pd.read_csv(os.path.join(dataset_folder, Metadata_filename))

    train_df = df[df["split"] == "train"]
    total_train_chips = len(train_df["chip_id"].unique())

    test_df = df[df["split"] == "test"]
    total_test_chips = len(test_df["chip_id"].unique())

    train_partitions = split_df(df=train_df, num_partitions=num_partitions)
    test_partitions = split_df(df=test_df, num_partitions=num_partitions)

    for i in range(num_partitions):
        partition_folder = os.path.join(output_folder, f"partition_{i}")
        if not os.path.exists(partition_folder):
            os.makedirs(partition_folder)

        print(f"Creating partition {i} in {partition_folder}")
        # Write metadata
        with open(os.path.join(partition_folder, Metadata_filename), 'w') as file:
            file.write(df[:0].to_csv(index=False))
            for chip_id in train_partitions[i]:
                chip_row = train_df[train_df["chip_id"] == chip_id]
                file.write(chip_row.to_csv(index=False, header=False))

            for chip_id in test_partitions[i]:
                chip_row = test_df[test_df["chip_id"] == chip_id]
                file.write(chip_row.to_csv(index=False, header=False))


    total_partitions_train_chips = 0
    total_partitions_test_chips = 0
    for i in range(num_partitions):
        partition_folder = os.path.join(output_folder, f"partition_{i}")
        vdf = pd.read_csv(os.path.join(partition_folder, Metadata_filename))

        print(f"Verifying partition {i} in {partition_folder}")
        partition_train_chips = len(vdf[vdf['split'] == 'train']["chip_id"].unique())
        partition_test_chips = len(vdf[vdf['split'] == 'test']["chip_id"].unique())

        print(f"    Train chips: {partition_train_chips}")
        print(f"    Test chips: {partition_test_chips}")
        total_partitions_train_chips += partition_train_chips
        total_partitions_test_chips += partition_test_chips

    print("Total original train chips: ", total_train_chips)
    print("Total partitions train chips: ", total_partitions_train_chips)
    print("Total original test chips: ", total_test_chips)
    print("Total partitions test chips: ", total_partitions_test_chips)

if __name__ == "__main__":

    if len(sys.argv) != 4:
        print(f"Syntax: python3 {sys.argv[0]} <dataset_folder> <num_partitions> <output_folder>")
        exit()

    dataset_folder = sys.argv[1]
    num_partitions = int(sys.argv[2])
    output_folder = sys.argv[3]

    partition_data_set(dataset_folder, num_partitions, output_folder)

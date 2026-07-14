# Terraflwr library

The **Terraflwr** library is a Python package that provides a framework for fine-tuning Geospatial Foundation Models (GFM) in a federated learning environment.
The library utilizes the Flower framework to enable distributed training across multiple clients, while GFM fine-tuning is based on the TerraTorch framework. 

In a nutshell, Terraflwr allows users to define the fine-tuning task with a terratorch standard configuration file and launch the fine.tuning in a Flower-enabled environment.


## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [End 2 End Example](#end-2-end-example)



## Installation
To install the library, download the code and run the following command in the root folder of the repository:

```shell
pip install -e .
```

## Usage

To launch the fine-tuning process, you need to run the following command in the root folder of the repository:


```shell
python -m terraflwr federated_training --output-file-path <TRAINED_MODEL_PATH> --terratorch-config <TERRATORCH_CONFIGURATION_PATH> --superlink <SUPERLINK_CONFIGURATION>
```

Where:
- <TRAINED_MODEL_PATH> is the path where the fine-tuned model will be saved on the flower server
- <TERRATORCH_CONFIGURATION_PATH> is the path to the terratorch configuration file that defines the fine-tuning task
- <SUPERLINK_CONFIGURATION> is the superlink configuration, it must be one of the available configurations of your flower config.toml

## End 2 End Example

In this example, we use docker to launch the flower server and clients. The example launches a fine-tuning of the Pritvhi EO 2.0 GFM on
the [Multi-Temporal Crop Classification with HLS Imagery across CONUS dataset](https://source.coop/clarkcga/multi-temporal-crop-classification). This dataset contains temporal Harmonized Landsat-Sentinel imagery of diverse land cover and crop type classes across the Contiguous United
States for the year 2022.

### Partitioning the dataset

After downloading the the [Multi-Temporal Crop Classification with HLS Imagery across CONUS dataset](https://source.coop/clarkcga/multi-temporal-crop-classification), you must split it into multiple partitions.
To do this, you can use the multi_crop_partition.py script, which is located in the examples folder of the repository. The script takes as input the path to the original dataset and the number of partitions to create. It will generate a folder for each partition, containing the corresponding data.

```shell
python multi_crop_partition.py <dataset_folder> <num_partitions> <output_folder>
```
Where:
- <dataset_folder> is the path to the original dataset
- <num_partitions> is the number of partitions to create
- <output_folder> is the path where the partitions will be saved

### Running the example
The example can be executed by running the run-flower-terratorch.sh script, which is located in the docker folder of the repository. 

Run the following command:

```shell
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>  --clients <NUM_CLIENTS>
```

Where:
- <DATA_PATH> is the path to the folder where the partitioned dataset is stored
- <DOCKER_CONTEXT_PATH> is the path to the folder where the Dockerfile is located (usually the root folder of the repository)
- <DOCKERFILE_PATH> is the path to the Dockerfile that will be used to build the necessary images, use the Dockerfile-terraflwr-superexec in the docker folder of the repository
- <NUM_CLIENTS> is the number of clients that will be launched in the federated learning environment

Other options for the script are documented in the script itself. You can run the script with no arguments to see them.

After running the script, you can clean up the environment by running the cleanup-flower-terratorch.sh script, which is located in the docker folder of the repository. 

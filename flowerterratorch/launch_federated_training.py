import argparse
from flwr.cli.run import run
from flowerterratorch.terratorch_serializer import serialize


def main():
    parser = argparse.ArgumentParser(description="Launch federated training")
    parser.add_argument(
        "--terratorch-config",
        type=str,
        required=True,
        help="Path to the TerraTorch configuration file",
    )

    parser.add_argument(
        "--output-file-path",
        type=str,
        required=True,
        help="Path to the model weights file",
    )
    args = parser.parse_args()

    # Serialize the configuration file
    serialized_config = serialize(args.terratorch_config)
    run_config_overrides = [f"terratorch_config_serialized='{str(serialized_config)}'", f"output_file_path='{args.output_file_path}'"]

    run(
        superlink="remote-deployment",
        #federation="remote-federation",
        stream=True,
        run_config_overrides=run_config_overrides
    )


if __name__ == "__main__":
    main()

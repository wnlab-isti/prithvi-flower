import argparse
from flwr.cli.run import run

from terraflwr.utils.terratorch_serializer import serialize


def cmdline_launch_federated_training(cmdlineargs):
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

    parser.add_argument(
        "--superlink",
        type=str,
        required=True,
        help="Superlink to use for the federated training run",
    )

    args, _ = parser.parse_known_args(args=cmdlineargs[2:])

    launch_federated_training(terratorch_config_file_path=args.terratorch_config, output_file_path=args.output_file_path,
                              superlink=args.superlink)


def launch_federated_training(terratorch_config_file_path, output_file_path, superlink):
    # Serialize the configuration file
    serialized_config = serialize(terratorch_config_file_path)
    run_config_overrides = [f"terratorch_config_serialized='{str(serialized_config)}'", f"output_file_path='{output_file_path}'"]

    run(
        superlink=superlink,
        stream=True,
        run_config_overrides=run_config_overrides
    )

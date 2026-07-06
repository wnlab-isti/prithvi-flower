import sys

from terraflwr.launch.launch_federated_training import cmdline_launch_federated_training


def main():
    if sys.argv[1] == "federated_training":
        cmdline_launch_federated_training(sys.argv)

        return

    print(f"Unknown command: {sys.argv[1]}. Supported commands: federated_training")

"""agbm: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from agbm.task import create_model

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    print(f"Context: {context}")
    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    serialized_config = context.run_config["terratorch_config_serialized"]
    output_file_path = context.run_config["output_file_path"]

    # Load global model
    global_model = create_model(serialized_config=serialized_config)
    # global_model.load_state_dict(torch.load('/home/ubuntu/Flower/Prithvi-Flower/models/Prithvi.pt', weights_only=True))
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_train=fraction_train, fraction_evaluate=fraction_evaluate)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr, "terratorch_config_serialized": serialized_config}),
        num_rounds=num_rounds,
    )

    # Save final model to disk
    print("--Saving final model (PyTorch Lightning)")
    state_dict = result.arrays.to_torch_state_dict()
    
    # Save as a PyTorch Lightning checkpoint
    checkpoint = {
        "state_dict": state_dict,
        "pytorch-lightning_version": "2.0.0", # Optional, but good practice
    }
    torch.save(checkpoint, output_file_path)

"""flowerterratorch: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from flowerterratorch.task import create_model

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    print(f"--Context: {context}")
    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    serialized_config = context.run_config["terratorch_config_serialized"]

    # Load global model
    print(f"--Creating model")
    global_model = create_model(serialized_config=serialized_config)
    print("--Loading model weights")
    #weights = torch.load('/Data/models/Prithvi-Initial.pt', weights_only=True)
    #global_model.load_state_dict(weights)
    arrays = ArrayRecord(global_model.state_dict())
   

    # Initialize FedAvg strategy
    print("--Creating strategy")
    strategy = FedAvg(fraction_train=fraction_train, fraction_evaluate=fraction_evaluate)

    # Start strategy, run FedAvg for `num_rounds`
    print("--Starting strategy")
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr, "terratorch_config_serialized": serialized_config}),
        num_rounds=num_rounds,
    )

    # Save final model to disk
    print("--Saving final model")
    state_dict = result.arrays.to_torch_state_dict()
    
    # Save as a PyTorch Lightning checkpoint
    checkpoint = {
        "state_dict": state_dict,
        "pytorch-lightning_version": "2.0.0", # Optional, but good practice
    }

    print(f"--Model being saved {checkpoint.keys()}")
    #torch.save(state_dict, "/Data/models/Prithvi-Final.pt")
    torch.save(checkpoint, "/Data/models/Prithvi-Final.pt")
    print("--Saved final model")

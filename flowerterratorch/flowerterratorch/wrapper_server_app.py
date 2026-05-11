"""agbm: A Flower / PyTorch app."""

import time
import torch
from typing import Iterable, Optional
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.common import Message
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from agbm.task import create_model


# --- START WRAPPER CLASS ---
class RetryGridWrapper(Grid):
    """A wrapper for the Flower Grid that adds retry logic
    to bypass the race condition bug during object pulling."""

    def __init__(self, grid: Grid, max_retries: int = 3, timeout: float = 120.0):
        self._grid = grid
        self.max_retries = max_retries
        self.timeout = timeout

    def set_run(self, run_id: int) -> None:
        self._grid.set_run(run_id)

    @property
    def run(self):
        return self._grid.run

    def create_message(self, *args, **kwargs) -> Message:
        print((f"[RetryGrid] Creating message"))
        return self._grid.create_message(*args, **kwargs)

    def get_node_ids(self) -> Iterable[int]:
        print((f"[RetryGrid] Getting node IDs"))
        return self._grid.get_node_ids()

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        print(f"[RetryGrid] Pushing {len(list(messages))} messages")
        return self._grid.push_messages(messages)

    def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Message]:
        print(f"[RetryGrid] Pulling messages for {len(list(message_ids))} message IDs")
        return self._grid.pull_messages(message_ids)

    def send_and_receive(
            self,
            messages: Iterable[Message],
            *,
            timeout: Optional[float] = None,
    ) -> Iterable[Message]:
        messages_list = list(messages)
        all_replies = []
        actual_timeout = timeout if timeout is not None else self.timeout
        actual_timeout = 360  # Override to 1 hour for testing, can be set via constructor

        for attempt in range(self.max_retries):
            if not messages_list:
                break

            print(f"[RetryGrid] Sending {len(messages_list)} messages (Attempt {attempt + 1}/{self.max_retries}) with actual timeout of {actual_timeout}")

            # Send messages and wait for replies
            time.sleep(10)
            replies = list(self._grid.send_and_receive(messages_list, timeout=actual_timeout))
            all_replies.extend(replies)
            print(f"[RetryGrid] Received {len(replies)} replies.")

            # Identify which clients replied successfully
            replied_node_ids = {reply.metadata.src_node_id for reply in replies}
            print(f"[RetryGrid] Clients that replied: {replied_node_ids}")

            # Filter messages to keep only those destined for clients that did NOT reply
            messages_list = [m for m in messages_list if m.metadata.dst_node_id not in replied_node_ids]
            print(f"[RetryGrid] {len(messages_list)} messages still missing after attempt {attempt + 1}.")

            if not messages_list:
                break  # All clients replied!

            print(f"[RetryGrid] Missing {len(messages_list)} replies (possible race condition). Retrying in 5 seconds...")
            time.sleep(5)

        return all_replies


# --- END WRAPPER CLASS ---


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

    # Wrap the original grid with our wrapper
    # Set a timeout long enough to allow clients to complete their training
    retry_grid = RetryGridWrapper(grid, max_retries=3, timeout=30)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=retry_grid,  # <--- Pass the wrapped grid here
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
        "pytorch-lightning_version": "2.0.0",  # Optional, but good practice
    }
    torch.save(checkpoint, output_file_path)

"""flowerterratorch: A Flower / PyTorch app."""

import io
import os.path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Result
from collections.abc import Callable, Iterable
from flwr.app import MessageType
from logging import INFO
from pathlib import Path
from flwr.common import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MetricRecord,
    RecordDict,
    log,
    logger
)
from flwr.serverapp.strategy.strategy_utils import log_strategy_start_info
from terraflwr.app.task import create_model
import time

# Create ServerApp
app = ServerApp()


class CustomFedAvg(FedAvg):

    def __init__(
            self,
            fraction_train: float = 1.0,
            fraction_evaluate: float = 1.0,
            min_train_nodes: int = 2,
            min_evaluate_nodes: int = 2,
            min_available_nodes: int = 2,
            weighted_by_key: str = "num-examples",
            arrayrecord_key: str = "arrays",
            configrecord_key: str = "config",
            train_metrics_aggr_fn: (
                    Callable[[list[RecordDict], str], MetricRecord] | None
            ) = None,
            evaluate_metrics_aggr_fn: (
                    Callable[[list[RecordDict], str], MetricRecord] | None
            ) = None,
            model_checkpoint_dir: str = "/Data/models",
    ) -> None:
        """Initialize the strategy."""
        super().__init__(
            fraction_train=fraction_train,
            fraction_evaluate=fraction_evaluate,
            min_train_nodes=min_train_nodes,
            min_evaluate_nodes=min_evaluate_nodes,
            min_available_nodes=min_available_nodes,
            weighted_by_key=weighted_by_key,
            arrayrecord_key=arrayrecord_key,
            configrecord_key=configrecord_key,
            train_metrics_aggr_fn=train_metrics_aggr_fn,
            evaluate_metrics_aggr_fn=evaluate_metrics_aggr_fn,
        )

        self.model_checkpoint_dir = model_checkpoint_dir

    def _update_best_loss(self, current_round: int, loss: float, arrays: ArrayRecord) -> None:
        """Update best loss and save model checkpoint if current loss is lower."""
        if loss < self.current_best_loss:
            self.current_best_loss = loss
            logger.log(INFO, "New best global model found: loss=%f", loss)

            if self.current_best_model_path is not None:
                logger.log(INFO, f"Deleting best global model found: {self.current_best_model_path}")
                Path.unlink(self.current_best_model_path)

            # Save the PyTorch model
            file_name = f"model-round_{current_round}-vloss_{loss:.10f}.pth"
            self.current_best_model_path = os.path.join(self.model_checkpoint_dir, file_name)

            state_dict = arrays.to_torch_state_dict()
            # Save as a PyTorch Lightning checkpoint
            checkpoint = {
                "state_dict": state_dict,
                "pytorch-lightning_version": "2.0.0",  # Optional, but good practice
            }
            torch.save(checkpoint, self.current_best_model_path)
            logger.log(INFO, "New best model saved to disk: %s", self.current_best_model_path)

    def start(
            self,
            grid: Grid,
            initial_arrays: ArrayRecord,
            num_rounds: int = 3,
            timeout: float = 3600,
            train_config: ConfigRecord | None = None,
            evaluate_config: ConfigRecord | None = None,
            evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
    ) -> Result:
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(
            num_rounds, initial_arrays, train_config, evaluate_config
        )
        self.summary()
        log(INFO, "")

        # Keep track of best loss
        self.current_best_loss = float('inf')
        self.current_best_model_path = None

        # Initialize if None
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        t_start = time.time()
        # Evaluate starting global parameters
        if evaluate_fn:
            res = evaluate_fn(0, initial_arrays)
            log(INFO, "Initial global evaluation results: %s", res)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

        arrays = initial_arrays

        for current_round in range(1, num_rounds + 1):
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            # -----------------------------------------------------------------
            # --- TRAINING (CLIENTAPP-SIDE) -----------------------------------
            # -----------------------------------------------------------------

            # Call strategy to configure training round
            # Send messages and wait for replies
            train_replies = grid.send_and_receive(
                messages=self.configure_train(
                    current_round,
                    arrays,
                    train_config,
                    grid,
                ),
                timeout=timeout,
            )

            # Aggregate train
            agg_arrays, agg_train_metrics = self.aggregate_train(
                current_round,
                train_replies,
            )

            # Log training metrics and append to history
            if agg_arrays is not None:
                result.arrays = agg_arrays
                arrays = agg_arrays
            if agg_train_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                result.train_metrics_clientapp[current_round] = agg_train_metrics

            # -----------------------------------------------------------------
            # --- EVALUATION (CLIENTAPP-SIDE) ---------------------------------
            # -----------------------------------------------------------------

            # Call strategy to configure evaluation round
            # Send messages and wait for replies
            evaluate_replies = grid.send_and_receive(
                messages=self.configure_evaluate(
                    current_round,
                    arrays,
                    evaluate_config,
                    grid,
                ),
                timeout=timeout,
            )

            # Aggregate evaluate
            agg_evaluate_metrics = self.aggregate_evaluate(
                current_round,
                evaluate_replies,
            )

            # Log training metrics and append to history
            if agg_evaluate_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_evaluate_metrics)
                result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

                self._update_best_loss(current_round, agg_evaluate_metrics["eval_loss"], arrays)

            # -----------------------------------------------------------------
            # --- EVALUATION (SERVERAPP-SIDE) ---------------------------------
            # -----------------------------------------------------------------

            # Centralized evaluation
            if evaluate_fn:
                log(INFO, "Global evaluation")
                res = evaluate_fn(current_round, arrays)
                log(INFO, "\t└──> MetricRecord: %s", res)
                if res is not None:
                    result.evaluate_metrics_serverapp[current_round] = res

        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", time.time() - t_start)
        log(INFO, "")
        log(INFO, "Final results:")
        log(INFO, "")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        log(INFO, "")

        return result

    # def aggregate_evaluate(
    # self,
    # server_round: int,
    # replies: Iterable[Message],
    # ) -> MetricRecord | None:

    # print(f"---CustomFedAvg.aggregate_evaluate: round={server_round}")
    # for message in replies:
    # print(f"---Reply: {message}")

    # metrics = super().aggregate_evaluate(server_round, replies)
    # print(f"---Metrics: {metrics}")

    # return metrics


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    log(INFO, f"Context: {context}")
    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    serialized_config = context.run_config["terratorch_config_serialized"]
    output_file_path = context.run_config["output_file_path"]
    output_file_dir = os.path.dirname(output_file_path)

    # Load global model
    log(INFO, f"Creating model")
    global_model = create_model(serialized_config=serialized_config)

    log(INFO, f"Model created")

    initial_model_file = Path('/Data/models/model-initial.pth')
    if initial_model_file.is_file():
        log(INFO, "Loading model weights")
        weights = torch.load(initial_model_file.as_posix(), weights_only=False)
        log(INFO, "Setting model weights")
        global_model.load_state_dict(weights['state_dict'])

    log(INFO, "Init Array Record from model state dict")
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    log(INFO, "Creating strategy")
    strategy = CustomFedAvg(fraction_train=fraction_train, fraction_evaluate=fraction_evaluate, model_checkpoint_dir=output_file_dir)

    # Start strategy, run FedAvg for `num_rounds`
    log(INFO, "Starting strategy")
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
        "pytorch-lightning_version": "2.0.0",  # Optional, but good practice
    }
    torch.save(checkpoint, output_file_path)

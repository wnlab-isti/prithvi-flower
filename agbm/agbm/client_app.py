"""agbm: A Flower / PyTorch app."""
import faulthandler
faulthandler.enable()

import time
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from agbm.task import create_model
from agbm.task import test as test_fn
from agbm.task import train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Initialize model to None to avoid UnboundLocalError in except block
    model = None

    # Retry configuration
    max_retries = 3
    retry_delay = 5  # seconds

    for attempt in range(max_retries):
        try:
            print(f"--Train start (Attempt {attempt + 1}/{max_retries})")

            # 1. Get configuration
            # Check if key exists to avoid KeyError
            if "terratorch_config_serialized" not in context.run_config:
                raise ValueError("Missing 'terratorch_config_serialized' in run_config")

            serialized_config = context.run_config["terratorch_config_serialized"]

            # 2. Load/Create model
            # Re-create model on each attempt to ensure fresh state
            model = create_model(serialized_config=serialized_config)

            # Load received weights
            # Check if 'arrays' exists in content
            if "arrays" in msg.content:
                model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
            else:
                print("Warning: No 'arrays' found in message content. Training from scratch/config.")

            # 3. Train
            train_data = train_fn(model, serialized_config)
            num_samples = train_data['size']
            print(f"--Train size: {num_samples}")

            # 4. Success - Return message
            model_record = ArrayRecord(model.state_dict())
            metrics = {
                "num-examples": num_samples
            }
            print(f"--Metrics: {metrics}")
            metric_record = MetricRecord(metrics)

            content = RecordDict({"arrays": model_record, "metrics": metric_record})
            return Message(content=content, reply_to=msg)

        except Exception as e:
            print(f"Exception during training (Attempt {attempt + 1}/{max_retries}): {e}")

            # If we have retries left, wait and continue loop
            if attempt < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                continue

            # If no retries left, return failure message to Server
            # Handle case where model might still be None
            if model is not None:
                model_record = ArrayRecord(model.state_dict())
            else:
                # If model creation failed, we can't return weights.
                # We return empty arrays or just metrics indicating failure.
                # Returning empty dict might cause issues depending on Strategy,
                # so we try to return an empty state dict if possible, or just fail gracefully.
                print("Critical: Model was not initialized. Returning empty record.")
                # Option: Create a dummy model to get structure, or just return empty
                try:
                    # Try to create a dummy model just for the structure if possible,
                    # otherwise we might have to let the exception propagate or return empty.
                    model = create_model(serialized_config=serialized_config)
                    model_record = ArrayRecord(model.state_dict())
                except:
                    # If we really can't create a model, we can't return valid parameters.
                    # We return an empty record. The server strategy must handle this.
                    # Alternatively, re-raising the exception is better than returning bad data
                    # but catching it prevents the 'bytes_sent cannot be zero' crash loop.
                    model_record = ArrayRecord({})

            metrics = {
                "num-examples": 0,
                "error": str(e) # Useful for debugging on server side
            }
            metric_record = MetricRecord(metrics)

            content = RecordDict({"arrays": model_record, "metrics": metric_record})
            return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""
    # ... (Keep existing evaluate code, but consider adding similar try/except safety)
    try:
        print(f"--Evaluate start")
        serialized_config = context.run_config["terratorch_config_serialized"]

        # Load the model and initialize it with the received weights
        model = create_model(serialized_config=serialized_config)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

        # Call the evaluation function
        num_samples, eval_data = test_fn(model, serialized_config)

        print(f"--Test size: {num_samples}")
        print(f"--Eval_data: {eval_data}")

        eval_dict = eval_data[0]

        metrics = {
            "eval_loss": eval_dict.get('test/loss', 0.0), # Use .get for safety
            "num-examples": num_samples
        }
        print(f"--Metrics: {metrics}")

        metric_record = MetricRecord(metrics)
        content = RecordDict({"metrics": metric_record})
        return Message(content=content, reply_to=msg)

    except Exception as e:
        print(f"Exception during evaluation: {e}")
        # Return failure metrics
        metrics = {"num-examples": 0, "eval_loss": 0.0, "error": str(e)}
        return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)
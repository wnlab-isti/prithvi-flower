"""flowerterratorch: A Flower / PyTorch app."""

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from flowerterratorch.task import create_model
from flowerterratorch.task import test as test_fn
from flowerterratorch.task import train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    print(f"--Train start with msg context.run_config: \n{context.run_config}")

    serialized_config = context.run_config["terratorch_config_serialized"]

    print(f"--serialized_config: \n{serialized_config}")

    # Load the model and initialize it with the received weights
    # model = create_model()
    model = create_model(serialized_config=serialized_config)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    # Call the training function
    train_data = train_fn(model, serialized_config)
    num_samples = train_data['size']
    print(f"--Train size: {num_samples}")

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "num-examples": num_samples
    }
    print(f"--Metrics: {metrics}")
    metric_record = MetricRecord(metrics)
    print(f"--Metric record: {metric_record}")
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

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

    # Construct and return reply Message
    # metrics = {
    #     "eval_loss": eval_loss,
    #     "eval_acc": eval_acc,
    #     "num-examples": len(valloader.dataset),
    # }
    metrics = {
        "eval_loss": eval_dict['test/loss'],
        ##     "eval_acc": eval_acc,
        "num-examples": num_samples

    }
    print(f"--Metrics: {metrics}")

    metric_record = MetricRecord(metrics)
    print(f"--Metric record: {metric_record}")
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)

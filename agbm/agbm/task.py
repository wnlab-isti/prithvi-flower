"""agbm: A Flower / PyTorch app."""

from lightning.pytorch.cli import LightningCLI
import lightning as L
import tempfile
import os

from agbm.terratorch_serializer import deserialize


class PrintCallback(L.Callback):

    def on_train_start(self, trainer, pl_module):
        print(f"--PrintCallback: on_train_start")
        # pl_module.log(f"on_train_start", 0)

    def on_train_end(self, trainer, pl_module):
        print(f"--PrintCallback: on_train_end")
        # pl_module.log(f"on_train_end", 0)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        print(f"--PrintCallback: on_train_batch_start batch_idx={batch_idx}")
        # pl_module.log(f"on_train_batch_start batch_idx={batch_idx}", 0)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        print(f"--PrintCallback: on_train_batch_end batch_idx={batch_idx}")
        # pl_module.log(f"on_train_batch_end batch_idx={batch_idx}", 0)


def _get_cli(serialized_config: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "ttorch_conf.yaml")
        print(f"Deserializing to {filepath}")
        deserialize(serialized_config=serialized_config, output_path=filepath)

        return LightningCLI(
            model_class=None,  # ignored because we load from config
            datamodule_class=None,  # ignored
            run=False,  # do not start training
            args=["--config", filepath],
        )


def create_model(serialized_config: str):
    return _get_cli(serialized_config=serialized_config).model


def create_datamodule(serialized_config: str):
    return _get_cli(serialized_config=serialized_config).datamodule


def create_trainer(serialized_config: str):
    return _get_cli(serialized_config=serialized_config).trainer


def train(model, serialized_config):
    """Train the model on the training set."""

    datamodule = create_datamodule(serialized_config=serialized_config)
    trainer = create_trainer(serialized_config=serialized_config)
    print(f"--Starting FIT with trainer={trainer} and datamodule={datamodule}")
    trainer.fit(model, datamodule=datamodule)
    print(f"--Completed FIT")
    return {
        'size': len(datamodule.train_dataloader().dataset)
    }


def test(model, serialized_config):
    """Validate the model on the test set."""

    datamodule = create_datamodule(serialized_config=serialized_config)
    trainer = create_trainer(serialized_config=serialized_config)
    print(f"--Starting TEST with trainer={trainer} and datamodule={datamodule}")
    test_results = trainer.test(model, datamodule=datamodule)
    print(f"--Completed TEST")

    size = len(datamodule.test_dataloader().dataset)

    return size, test_results

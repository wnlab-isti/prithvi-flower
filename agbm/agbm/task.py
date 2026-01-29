"""agbm: A Flower / PyTorch app."""

from lightning.pytorch import seed_everything
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import CSVLogger
from terratorch.datamodules.biomassters import BioMasstersNonGeoDataModule
from terratorch.tasks import PixelwiseRegressionTask
import lightning as L
from lightning.pytorch.callbacks import RichProgressBar, LearningRateMonitor, EarlyStopping
from terratorch.datasets.transforms import FlattenTemporalIntoChannels, UnflattenTemporalFromChannels
import albumentations
from albumentations.pytorch import ToTensorV2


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


def _get_cli():
    return LightningCLI(
        model_class=None,  # ignored because we load from config
        datamodule_class=None,  # ignored
        run=False,  # do not start training
        args=["--config", "terratorch-config.yaml"],
    )


def create_model():
    return _get_cli().model


def create_datamodule():
    return _get_cli().datamodule


def create_trainer():
    return _get_cli().trainer


def train(model):
    """Train the model on the training set."""

    datamodule = create_datamodule()
    trainer = create_trainer()
    trainer.fit(model, datamodule=datamodule)
    return {
        'size': len(datamodule.train_dataloader().dataset)
    }


def test(model):
    """Validate the model on the test set."""

    datamodule = create_datamodule()
    trainer = create_trainer()
    test_results = trainer.test(model, datamodule=datamodule)

    size = len(datamodule.test_dataloader().dataset)

    return size, test_results

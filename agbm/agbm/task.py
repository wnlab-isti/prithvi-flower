"""agbm: A Flower / PyTorch app."""

from terratorch import BACKBONE_REGISTRY
import torch
import pickle
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import CSVLogger
from terratorch.datamodules.biomassters import BioMasstersNonGeoDataModule
from terratorch.tasks import PixelwiseRegressionTask
import lightning as L
from lightning.pytorch.callbacks import RichProgressBar, LearningRateMonitor, EarlyStopping
from terratorch.datasets.transforms import FlattenTemporalIntoChannels, UnflattenTemporalFromChannels
from torch.optim.lr_scheduler import StepLR
from torch.optim import AdamW
import albumentations
from albumentations.pytorch import ToTensorV2
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor


class PrintCallback(L.Callback):
    
    def on_train_start(self, trainer, pl_module):
        print(f"--PrintCallback: on_train_start")
        #pl_module.log(f"on_train_start", 0)
        
    def on_train_end(self, trainer, pl_module):
        print(f"--PrintCallback: on_train_end")
        #pl_module.log(f"on_train_end", 0)
        
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        print(f"--PrintCallback: on_train_batch_start batch_idx={batch_idx}")
        #pl_module.log(f"on_train_batch_start batch_idx={batch_idx}", 0)
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        print(f"--PrintCallback: on_train_batch_end batch_idx={batch_idx}")
        #pl_module.log(f"on_train_batch_end batch_idx={batch_idx}", 0)

seed_everything(0)



def create_model():
    
    model = PixelwiseRegressionTask(
            model_args={
                'backbone_pretrained': True,
                'backbone': 'terratorch_prithvi_eo_v2_300',
                'decoder': 'UperNetDecoder',
                'rescale': True,
                'backbone_bands': ['BLUE', 'GREEN', 'RED', 'NIR_NARROW', 'SWIR_1' , 'SWIR_2'],
                'head_dropout': 0.1,
                'decoder_channels': 512,
                'backbone_num_frames': 4,
                'necks': [
                           {
                               'name': 'SelectIndices',
                               'indices': [5, 11, 17, 23]
                           },
                           {
                               'name': 'ReshapeTokensToImage',
                               'effective_time_dim': 4
                           }
                       ]
            },
            freeze_backbone=False,
            freeze_decoder=False,
            lr=0.0001,
            model_factory='EncoderDecoderFactory',
            optimizer='AdamW',
            optimizer_hparams={
                'weight_decay': 0.05
            },
            scheduler='StepLR',
            scheduler_hparams={
                'step_size': 10,
                'gamma': 0.9
            }
    )
    
    return model


def create_datamodule():
    
    datamodule = BioMasstersNonGeoDataModule(batch_size=3, 
                    num_workers=4,
                    # num_workers=12,
                    bands=['BLUE', 'GREEN', 'RED', 'NIR_NARROW', 'SWIR_1' , 'SWIR_2'],
                    train_transform=[FlattenTemporalIntoChannels(), albumentations.Resize(height=224, width=224),
                                     albumentations.Flip(), ToTensorV2(), UnflattenTemporalFromChannels(n_timesteps=4)],
                    val_transform=[FlattenTemporalIntoChannels(), albumentations.Resize(height=224, width=224),
                                     albumentations.Flip(), ToTensorV2(), UnflattenTemporalFromChannels(n_timesteps=4)],
                    data_root=f"/Data", #'/media/pbaronti/HDD-SEAGATE/Datasets/',  # https://huggingface.co/datasets/ibm-nasa-geospatial/BioMassters
                    sensors=["S2"], as_time_series=True, use_four_frames=True)
    
    return datamodule


def create_trainer():
    
    logger = CSVLogger(f"/Data/logs", name="flwr-agbm", flush_logs_every_n_steps=1)

    trainer = L.Trainer(accelerator='auto', strategy='auto', devices='auto', num_nodes=1,
                    precision='bf16-mixed', # precision='16-mixed',
                    logger=logger,
                    callbacks=[RichProgressBar(), LearningRateMonitor(logging_interval='epoch'),
                               EarlyStopping(patience=20, monitor='val/loss'), PrintCallback()],
                    max_epochs=1, check_val_every_n_epoch=1, log_every_n_steps=1,
                    enable_checkpointing=True, default_root_dir='.')

    return trainer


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
    

from terratorch.datamodules import BioMasstersNonGeoDataModule
from collections.abc import Sequence
from typing import Any

import albumentations as A
from terratorch.datamodules.utils import wrap_in_compose_is_list
from torch.utils.data import DataLoader

from terratorch.datamodules.generic_multimodal_data_module import MultimodalNormalize
from terratorch.datamodules.generic_pixel_wise_data_module import Normalize
from terratorch.datasets import BioMasstersNonGeo
from torchgeo.datamodules import NonGeoDataModule
from kornia.augmentation import AugmentationSequential


class FixBioMasstersNonGeoDataModule(BioMasstersNonGeoDataModule):
    """Fix implementation of NonGeo LightningDataModule for BioMassters datamodule."""

    def __init__(
            self,
            data_root: str,
            batch_size: int = 4,
            num_workers: int = 0,
            bands: dict[str, Sequence[str]] | Sequence[str] = BioMasstersNonGeo.all_band_names,
            train_transform: A.Compose | None | list = None,
            val_transform: A.Compose | None | list = None,
            test_transform: A.Compose | None | list = None,
            predict_transform: A.Compose | None | list = None,
            aug: AugmentationSequential = None,
            drop_last: bool = True,
            sensors: Sequence[str] = ["S1", "S2"],
            as_time_series: bool = False,
            metadata_filename: str = BioMasstersNonGeoDataModule.default_metadata_filename,
            max_cloud_percentage: float | None = None,
            max_red_mean: float | None = None,
            include_corrupt: bool = True,
            subset: float = 1,
            seed: int = 42,
            use_four_frames: bool = False,
            **kwargs: Any,
    ) -> None:
        """
        Initializes the DataModule for the non-geospatial BioMassters datamodule.

        Args:
            data_root (str): Root directory containing the dataset.
            batch_size (int, optional): Batch size for DataLoaders. Defaults to 4.
            num_workers (int, optional): Number of workers for data loading. Defaults to 0.
            bands (dict[str, Sequence[str]] | Sequence[str], optional): Band configuration; either a dict mapping sensors to bands or a list for the first sensor.
                Defaults to BioMasstersNonGeo.all_band_names
            train_transform (A.Compose | None | list, optional): Transformations for training data.
            val_transform (A.Compose | None | list, optional): Transformations for validation data.
            test_transform (A.Compose | None | list, optional): Transformations for testing data.
            predict_transform (A.Compose | None | list, optional): Transformations for prediction data.
            aug (AugmentationSequential, optional): Augmentation or normalization to apply. Defaults to normalization if not provided.
            drop_last (bool, optional): Whether to drop the last incomplete batch. Defaults to True.
            sensors (Sequence[str], optional): List of sensors to use (e.g., ["S1", "S2"]). Defaults to ["S1", "S2"].
            as_time_series (bool, optional): Whether to treat data as a time series. Defaults to False.
            metadata_filename (str, optional): Metadata filename. Defaults to "The_BioMassters_-_features_metadata.csv.csv".
            max_cloud_percentage (float | None, optional): Maximum allowed cloud percentage. Defaults to None.
            max_red_mean (float | None, optional): Maximum allowed red band mean. Defaults to None.
            include_corrupt (bool, optional): Whether to include corrupt data. Defaults to True.
            subset (float, optional): Fraction of the dataset to use. Defaults to 1.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
            use_four_frames (bool, optional): Whether to use a four frames configuration. Defaults to False.
            **kwargs: Additional keyword arguments.

        Returns:
            None.
        """

        train_transform = wrap_in_compose_is_list(train_transform)
        val_transform = wrap_in_compose_is_list(val_transform)
        test_transform = wrap_in_compose_is_list(test_transform)
        predict_transform = wrap_in_compose_is_list(predict_transform)

        super().__init__(
            data_root,
            batch_size,
            num_workers,
            bands,
            train_transform,
            val_transform,
            test_transform,
            predict_transform,
            aug,
            drop_last,
            sensors,
            as_time_series,
            metadata_filename,
            max_cloud_percentage,
            max_red_mean,
            include_corrupt,
            subset,
            seed,
            use_four_frames,
            **kwargs
        )

import glob
import os
from enum import Enum
from functools import partial
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pytorch_lightning as pl
import torch
import torch.multiprocessing
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import ujson
from new_resnet import resnet18_drop
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models
from utils import (
    evaluate_model,
    evaluate_model_regression,
    minimise_loss,
    prepare_scalers,
)

import wandb


class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=1.0):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + "(mean={0}, std={1})".format(
            self.mean, self.std
        )


class VariantMode(Enum):
    INVARIANT = 1
    VARIANT = 2


class NetType(Enum):
    MLP = 0
    CNN = 1
    VGG = 2


os.environ["WANDB_MODE"] = "offline"
BATCH_SIZE = 128

SUFFIX_NAME = "-wide-interpolated-invariant"

if os.environ["WANDB_MODE"] != "offline":
    wandb.init(project="PIMM-NetDetection")

KEY_HEADS = dict(
    Ms1=np.linspace(0.2, 1.8, 6),
    Ms2=np.linspace(0.2, 1.8, 6),
    J=np.linspace(-3e-4, 3e-4, 3),  # for wider it's 5
    Ku1=np.linspace(5e3, 5e6, 8),  # change for wider
    Ku2=np.linspace(5e3, 5e6, 8),
    K1theta=np.asarray([0, 90]),
    K2theta=np.asarray([0, 90]),
)
KEY_HEADS = {k: v.tolist() for k, v in KEY_HEADS.items()}
KEYS = {
    "Ms1": {"min": 0.2, "max": 1.8},
    "Ms2": {"min": 0.2, "max": 1.8},
    "J": {"min": -3e-4, "max": 3e-4},
    # "Ku1": {"min": 10e2, "max": 1000e3},
    # "Ku2": {"min": 10e2, "max": 1000e3
    "Ku1": {"min": 5e3, "max": 5e6},
    "Ku2": {"min": 5e3, "max": 5e6},
    "K1theta": {"min": 0, "max": 90},
    "K2theta": {"min": 0, "max": 90},
}
GUESS_KEYS = ["Ms1", "Ms2", "Ku1", "Ku2"]
PAIR_KEYS = (("Ms1", "Ms2"), ("Ku1", "Ku2"))


class PhysicsDataset(Dataset):
    def __init__(
        self,
        data_dir,
        keys,
        transform=None,
        mode: NetType = NetType.MLP,
        noise: float = 0.01,
        head_mode: bool = False,
    ):
        super().__init__()
        self.head_mode = head_mode
        self.data_dir = data_dir
        self.transform = transform
        self.spectral_path = Path(data_dir) / f"spectra{SUFFIX_NAME}"
        self.gt_path = Path(data_dir) / f"GT{SUFFIX_NAME}"
        self.all_files = glob.glob(str(self.spectral_path / "*.npz".format(data_dir)))
        self.KEYS = keys
        self.mode = mode
        self.noise = noise
        self.input_scaler = joblib.load(
            f"./data/input_scaler{SUFFIX_NAME}.pkl",
        )
        self.output_scaler = joblib.load(
            f"./data/target_scaler_{len(keys)}{SUFFIX_NAME}.pkl",
        )

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, index):
        with np.load(self.all_files[index]) as data:
            pdata = data["spectrum"]
        parameters = ujson.load(
            open(
                self.gt_path
                / os.path.basename(self.all_files[index]).replace(".npz", ".json"),
                "r",
            )
        )["variable_params"]
        if self.mode == NetType.CNN or self.mode == NetType.VGG:
            pdata = torch.tensor(pdata, dtype=torch.float).unsqueeze(0)
        elif self.mode == NetType.MLP:
            pdata = torch.tensor(
                self.input_scaler.transform(pdata.flatten().reshape(1, -1)),
                dtype=torch.float,
            ).squeeze()
        else:
            raise ValueError("Unknown network type!")
        if self.transform:
            pdata = self.transform(pdata)

        if self.head_mode:
            gt_tensor = {
                k: torch.tensor(KEY_HEADS[k].index(parameters[k]), dtype=torch.long)
                for i, k in enumerate(self.KEYS)
            }
        else:
            # create output tensor with normalised weights
            out_vector = np.asarray([parameters[k] for k in self.KEYS])
            gt_tensor = torch.tensor(
                self.output_scaler.transform(out_vector.reshape(1, -1)),
                dtype=torch.float,
            ).squeeze()

        return {
            "spectrum": pdata,
            "gt_tensor": gt_tensor,
            "filename": self.all_files[index],
        }


class BaseModel(pl.LightningModule):
    def __init__(
        self,
        lr: float,
        loss_type: str = "mse",
        in_keys: List[str] = GUESS_KEYS,
        variant_mode: VariantMode = VariantMode.INVARIANT,
        head_mode: bool = True,
        lr_decrease: int = 35,
    ):
        super().__init__()
        self.save_hyperparameters()
        if loss_type == "mse":
            self.loss = nn.MSELoss()
        elif loss_type == "huber":
            self.loss = nn.HuberLoss()
        elif loss_type == "ce":
            self.loss = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        self.in_keys = in_keys
        self.variant_mode = variant_mode
        self.setup_mode(head_mode=head_mode)

    def setup_mode(self, head_mode: bool):
        step_fn = self._step_headless
        epoch_end_fn = self._epoch_end_headless
        if head_mode:
            step_fn = self._step_head
            epoch_end_fn = self._epoch_end_head
        self.validation_step = partial(step_fn, log_key="val")
        self.training_step = partial(step_fn, log_key="train")
        self.test_step = partial(step_fn, log_key="test")

        #  After upgrade those won't work -- we don't need them
        # self.on_validation_epoch_end = partial(epoch_end_fn, log_key="val")
        # self.on_test_epoch_end = partial(epoch_end_fn, log_key="test")

    def _step_headless(self, batch, batch_idx, log_key):
        x = batch["spectrum"]
        y = batch["gt_tensor"]
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        bs = x.shape[0]
        main_key = f"{log_key}_loss"
        self.log(main_key, loss, prog_bar=True, batch_size=bs)
        if log_key == "train":
            main_key = "loss"
        return {main_key: loss, "true": y, "pred": y_hat}

    def _step_head(self, batch, batch_idx, log_key):
        x = batch["spectrum"]
        y = batch["gt_tensor"]
        bs = x.shape[0]

        y_hat = self.forward(x)
        accumulated_loss = 0
        if self.variant_mode == VariantMode.INVARIANT:
            y = minimise_loss(
                loss_fn=self.loss, pair_keys=PAIR_KEYS, bs=x.shape[0], y=y, y_hat=y_hat
            )
        for k, v in y_hat.items():
            accumulated_loss += self.loss(v, y[k])
        main_key = f"{log_key}_loss"
        self.log(main_key, accumulated_loss, prog_bar=True, batch_size=bs)
        if log_key == "train":
            main_key = "loss"
        return {main_key: accumulated_loss, "true": y, "pred": y_hat}

    def _epoch_end_head(self, outputs, log_key):
        main_key = f"{log_key}_loss"
        if log_key == "train":
            main_key = "loss"
        avg_loss = torch.stack([x[main_key] for x in outputs]).mean()
        self.log(f"avg_{log_key}_loss", avg_loss, prog_bar=True)
        if log_key == "train":  # for train we return nothing
            return None
        return {main_key: avg_loss}

    def _epoch_end_headless(self, outputs, log_key):
        main_key = f"{log_key}_loss"
        if log_key == "train":
            main_key = "loss"
        avg_loss = torch.stack([x[main_key] for x in outputs]).mean()
        y = torch.cat([x["true"] for x in outputs])
        y_hat = torch.cat([x["pred"] for x in outputs])
        mae = torch.abs((y - y_hat) / y).mean()
        self.log(f"avg_{log_key}_mae", mae, prog_bar=True)
        self.log(f"avg_{log_key}_loss", avg_loss, prog_bar=True)
        if log_key == "train":  # for train we return nothing
            return None
        return {f"{log_key}_loss": avg_loss, f"avg_{log_key}_mae": mae}

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        # decreases by a factor of 10
        scheduler = torch.optim.lr_scheduler.StepLR(
            opt, step_size=self.hparams.lr_decrease, gamma=0.1
        )
        return [opt], [scheduler]

    def _construct_heads(self, first_dim: int, keys) -> nn.ModuleDict:
        heads = {}
        for head_name in keys:
            heads[head_name] = nn.Linear(first_dim, len(KEY_HEADS[head_name]))
        heads = nn.ModuleDict(heads)
        return heads


class PhysicsModel(BaseModel):
    def __init__(
        self,
        num_output_params: int,
        in_feature: int,
        lr: float = 1e-4,
        loss_type: str = "mse",
        keep_prob: float = 0.9,
        head_mode: bool = True,
        keys: list = GUESS_KEYS,
        variant_mode: VariantMode = VariantMode.INVARIANT,
    ):
        super().__init__(
            lr=lr, loss_type=loss_type, variant_mode=variant_mode, head_mode=head_mode
        )
        self.head = nn.Linear(in_features=512, out_features=num_output_params)
        self.head_mode = head_mode
        if self.head_mode:
            self.head = self._construct_heads(first_dim=512, keys=keys)
        self.base_model = nn.Sequential(
            nn.Linear(in_features=in_feature, out_features=1024),
            nn.ReLU(),
            nn.Dropout(p=1 - keep_prob),
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Dropout(p=1 - keep_prob),
        )

    def forward(self, x):
        x = self.base_model(x)
        if self.head_mode:
            return {k: F.softmax(self.head[k](x), dim=1) for k in self.head}
        return self.head(x)


class ResnetFinetune(BaseModel):
    def __init__(
        self,
        n_output: int,
        lr: float,
        loss_type: str = "mse",
        head_mode: bool = True,
        keys: list = GUESS_KEYS,
        variant_mode: VariantMode = VariantMode.INVARIANT,
    ) -> None:
        super().__init__(
            lr=lr, loss_type=loss_type, variant_mode=variant_mode, head_mode=head_mode
        )
        # self.model = models.resnet18(weights=None)

        self.model = resnet18_drop()

        self.model.conv1 = nn.Conv2d(
            1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False
        )
        self.head_mode = head_mode
        if not head_mode:
            self.model.fc = nn.Linear(512, n_output)
        else:
            self.model.fc = nn.Linear(512, 256)
            self.heads = self._construct_heads(first_dim=256, keys=keys)

    def forward(self, x):
        x = self.model(x)
        if self.head_mode:
            actv = F.relu(x)
            return {k: F.softmax(self.heads[k](actv), dim=1) for k in self.heads}
        return x


class VGGFinetune(BaseModel):
    def __init__(
        self,
        n_output: int,
        lr: float,
        loss_type: str = "mse",
        head_mode: bool = True,
        keys: list = GUESS_KEYS,
        variant_mode: VariantMode = VariantMode.INVARIANT,
    ) -> None:
        super().__init__(
            lr=lr, loss_type=loss_type, variant_mode=variant_mode, head_mode=head_mode
        )
        self.model = models.vgg11_bn(weights=None)
        self.model.features[0] = nn.Conv2d(
            1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
        )
        self.head_mode = head_mode
        if not head_mode:
            self.model.classifier[-1] = nn.Linear(4096, n_output)
        else:
            self.model.classifier[-1] = nn.Linear(4096, 512)
            self.heads = self._construct_heads(first_dim=512, keys=keys)

    def forward(self, x):
        x = self.model(x)
        if self.head_mode:
            actv = F.relu(x)
            return {k: F.softmax(self.heads[k](actv), dim=1) for k in self.heads}
        return x


if __name__ == "__main__":
    pl.seed_everything(42)
    in_keys = GUESS_KEYS
    prepare_scalers(suffix=SUFFIX_NAME, full_keys=KEYS, limited_keys=in_keys)
    mode = NetType.CNN
    variant_mode = VariantMode.INVARIANT
    head_mode = True
    loss_type = "mse"
    if head_mode:
        loss_type = "ce"

    lr = 1e-4
    transform = transforms.Compose(
        [
            transforms.Normalize(mean=[-2.7122], std=[9.0594]),
            # transforms.RandomCrop(size=(100, 100)),
            AddGaussianNoise(0.0, 1.0),
        ]
    )
    if mode == NetType.CNN:
        model = ResnetFinetune(
            n_output=len(in_keys),
            lr=lr,
            head_mode=head_mode,
            loss_type=loss_type,
            variant_mode=variant_mode,
            keys=in_keys,
        )
    elif mode == NetType.VGG:
        model = VGGFinetune(
            n_output=len(in_keys),
            lr=lr,
            head_mode=head_mode,
            loss_type=loss_type,
            variant_mode=variant_mode,
            keys=in_keys,
        )

    elif mode == NetType.MLP:
        model = PhysicsModel(
            in_feature=150 * 150,
            lr=lr,
            num_output_params=len(in_keys),
            head_mode=head_mode,
            keys=in_keys,
            loss_type=loss_type,
            variant_mode=variant_mode,
        )
        transform = None
    else:
        raise ValueError("Unknown net mode")

    dataset = PhysicsDataset(
        Path("data"), transform=transform, keys=in_keys, mode=mode, head_mode=head_mode
    )
    train_set, val_set, test_set = random_split(
        dataset=dataset,
        lengths=[0.7, 0.2, 0.1],
        generator=torch.Generator().manual_seed(42),
    )
    train_dataloader = DataLoader(
        train_set, batch_size=BATCH_SIZE, num_workers=16, shuffle=True
    )
    val_dataloader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )

    test_dataloader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )

    trainer = pl.Trainer(
        log_every_n_steps=5,
        devices=1,
        accelerator="cuda",
        max_epochs=150,
        enable_checkpointing=pl.callbacks.ModelCheckpoint(
            "checkpoints",
            save_top_k=1,
            verbose=False,
            monitor="val_loss",
            mode="min",
        ),
        logger=pl.loggers.WandbLogger(
            name="physics_model",
            project="PIMM-NetDetection",
            log_model=True,
        ),
        callbacks=[
            pl.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                verbose=True,
                mode="min",
            ),
        ],
    )

    if head_mode:
        evaluate_model(
            model=model,
            pair_keys=PAIR_KEYS,
            in_keys=in_keys,
            test_dataloader=test_dataloader,
            key_heads=KEY_HEADS,
        )
    else:
        evaluate_model_regression(
            model, in_keys=in_keys, test_dataloader=test_dataloader
        )
    trainer.fit(model, train_dataloader, val_dataloaders=val_dataloader)
    trainer.test(dataloaders=test_dataloader)
    best_ckpt = trainer.checkpoint_callback.best_model_path
    if mode == NetType.CNN or mode == NetType.VGG:
        model = ResnetFinetune.load_from_checkpoint(best_ckpt)
    elif mode == NetType.MLP:
        model = PhysicsModel.load_from_checkpoint(best_ckpt)
    else:
        raise ValueError("Unknown net type")
    if head_mode:
        print("Eval check")
        evaluate_model(
            model=model,
            pair_keys=PAIR_KEYS,
            in_keys=in_keys,
            test_dataloader=test_dataloader,
            key_heads=KEY_HEADS,
        )
        print("------")
        print("Training check")
        evaluate_model(
            model=model,
            pair_keys=PAIR_KEYS,
            in_keys=in_keys,
            test_dataloader=train_dataloader,
            key_heads=KEY_HEADS,
        )
    else:
        evaluate_model_regression(
            model, in_keys=in_keys, test_dataloader=test_dataloader
        )

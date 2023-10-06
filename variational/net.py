import glob
import os
from pathlib import Path

import joblib
import numpy as np
import pytorch_lightning as pl
import torch
import torch.multiprocessing
import torch.nn as nn
import torch.nn.functional as F
import ujson as json
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models
import torchvision.transforms as transforms

import wandb

os.environ["WANDB_MODE"] = "offline"
BATCH_SIZE = 128
# wandb.init(project="PIMM-NetDetection")
KEYS = {
    # Wide data ranges
    # Ms1 = np.linspace(0.2, 1.8, N)
    # Ms2 = np.linspace(0.2, 1.8, N)
    # J = np.linspace(-1e-3, 1e-3, N)
    # Ku1 = np.linspace(10e2, 1000e3, N)
    # Ku2 = np.linspace(10e2, 1000e3, N)
    # K1theta = [0, 90]
    # K2theta = [0, 90]
    "Ms1": {"min": 0.2, "max": 1.8},
    "Ms2": {"min": 0.2, "max": 1.8},
    "J": {"min": -3e-4, "max": 3e-4},
    "Ku1": {"min": 10e2, "max": 1000e3},
    "Ku2": {"min": 10e2, "max": 1000e3},
    "K1theta": {"min": 0, "max": 90},
    "K2theta": {"min": 0, "max": 90},
}
GUESS_KEYS = ["Ms1", "Ms2", "Ku1", "Ku2"]


def initialise_scalers():
    from sklearn.preprocessing import StandardScaler
    from tqdm.notebook import tqdm
    import ujson as json
    import joblib
    import glob

    input_scaler = StandardScaler()
    target_scaler_7 = StandardScaler()
    target_scaler_4 = StandardScaler()
    # read all the GT data
    output_data_7 = []
    output_data_4 = []
    for fn in glob.glob("./data/GT-wide-interpolated2/*.json"):
        data = json.load(open(fn, "r"))

        output_data_7.append([data["variable_params"][k] for k in KEYS])
        output_data_4.append([data["variable_params"][k] for k in GUESS_KEYS])

    input_data = []
    for fn in tqdm(glob.glob("./data/spectra-wide-interpolated2/*.npz")):
        data = np.load(fn)
        input_data.append(data["spectrum"].flatten())

    input_scaler.fit(input_data)
    target_scaler_7.fit(output_data_7)
    target_scaler_4.fit(output_data_4)
    joblib.dump(input_scaler, "./data/input_scaler.pkl")
    joblib.dump(target_scaler_4, "./data/target_scaler_4.pkl")
    joblib.dump(target_scaler_7, "./data/target_scaler_7.pkl")


class PhysicsDataset(Dataset):
    def __init__(
        self, data_dir, keys, transform=None, mode: str = "MLP", noise: float = 0.01
    ):
        super().__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.spectral_path = Path(data_dir) / "spectra-wide-interpolated2"
        self.gt_path = Path(data_dir) / "GT-wide-interpolated2"
        self.all_files = glob.glob(str(self.spectral_path / "*.npz".format(data_dir)))
        self.KEYS = keys
        self.mode = mode
        self.noise = noise
        self.input_scaler = joblib.load(
            "./data/input_scaler.pkl",
        )
        self.output_scaler = joblib.load(
            f"./data/target_scaler_{len(keys)}.pkl",
        )

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, index):
        with np.load(self.all_files[index]) as data:
            pdata = data["spectrum"]
        # normalize data
        # pdata = pdata / pdata.sum(0, keepdims=True)
        parameters = json.load(
            open(
                self.gt_path
                / os.path.basename(self.all_files[index]).replace(".npz", ".json"),
                "r",
            )
        )["variable_params"]
        if self.mode == "CNN":
            pdata = torch.tensor(pdata, dtype=torch.float).unsqueeze(0)
        else:
            pdata = torch.tensor(
                self.input_scaler.transform(pdata.flatten().reshape(1, -1)),
                dtype=torch.float,
            ).squeeze()
        if self.transform:
            pdata = self.transform(pdata)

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
    def __init__(self, lr: float, loss_type: str = "mse"):
        super().__init__()
        self.save_hyperparameters()
        if loss_type == "mse":
            self.loss = nn.MSELoss()
        elif loss_type == "huber":
            self.loss = nn.HuberLoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def training_step(self, batch, batch_idx):
        x = batch["spectrum"]
        y = batch["gt_tensor"]
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x = batch["spectrum"]
        y = batch["gt_tensor"]
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        self.log("val_loss", loss, prog_bar=False)
        return {"val_loss": loss, "true": y, "pred": y_hat}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        y = torch.cat([x["true"] for x in outputs])
        y_hat = torch.cat([x["pred"] for x in outputs])
        mae = torch.abs((y - y_hat) / y).mean()
        self.log("avg_val_mae", mae, prog_bar=True)
        self.log("avg_val_loss", avg_loss, prog_bar=True)
        return {"val_loss": avg_loss, "avg_val_mae": mae}

    def test_step(self, batch, batch_indx):
        x = batch["spectrum"]
        y = batch["gt_tensor"]
        y_hat = self.forward(x)
        return {"true": y, "pred": y_hat}

    def test_epoch_end(self, outputs):
        y = torch.cat([x["true"] for x in outputs])
        y_hat = torch.cat([x["pred"] for x in outputs])
        mae = torch.abs((y - y_hat) / y).mean()
        self.log("avg_test_mae", mae, prog_bar=True)
        return {"avg_test_mae": mae}

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        return opt


class PhysicsModel(BaseModel):
    def __init__(
        self,
        num_output_params: int,
        in_feature: int,
        lr: float = 1e-4,
        loss_type: str = "mse",
        keep_prob: float = 0.9,
    ):
        super().__init__(lr=lr, loss_type=loss_type)

        self.model = nn.Sequential(
            nn.Linear(in_features=in_feature, out_features=1024),
            nn.ReLU(),
            nn.Dropout(p=1 - keep_prob),
            nn.Linear(in_features=1024, out_features=2048),
            nn.ReLU(),
            nn.Dropout(p=1 - keep_prob),
            nn.Linear(in_features=2048, out_features=512),
            nn.ReLU(),
            nn.Dropout(p=1 - keep_prob),
            nn.Linear(in_features=512, out_features=num_output_params),
        )

    def forward(self, x):
        return self.model(x)


class ResnetFinetune(BaseModel):
    def __init__(self, n_output: int, lr: float, loss_type: str = "mse") -> None:
        super().__init__(lr=lr, loss_type=loss_type)
        self.resnet = models.resnet18(pretrained=False)
        self.resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False
        )
        self.resnet.fc = nn.Linear(512, n_output)

    def forward(self, x):
        return self.resnet(x)


if __name__ == "__main__":
    pl.seed_everything(42)
    transform = transforms.Compose(
        [
            transforms.Normalize(mean=[-2.7122], std=[9.0594]),
        ]
    )
    transform = None
    in_keys = GUESS_KEYS
    dataset = PhysicsDataset(
        Path("data"), transform=transform, keys=GUESS_KEYS, mode="CNN"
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

    model = ResnetFinetune(n_output=len(GUESS_KEYS), lr=1e-4)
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
    trainer.fit(model, train_dataloader, val_dataloaders=val_dataloader)
    trainer.test(dataloaders=test_dataloader)

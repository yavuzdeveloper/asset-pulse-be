
from pathlib import Path

import lightning.pytorch as pl

from lightning.pytorch.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)

from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import MAE

from build_tft_datasets import (
    training_dataset,
    train_loader,
    validation_loader,
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

# Keep the previous model untouched.
MODEL_DIR = ROOT_DIR / "models" / "tft_relative"

LOG_DIR = MODEL_DIR / "logs"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

MAX_EPOCHS = 40

LEARNING_RATE = 0.001

HIDDEN_SIZE = 16

ATTENTION_HEAD_SIZE = 2

DROPOUT = 0.2

HIDDEN_CONTINUOUS_SIZE = 8


# --------------------------------------------------
# 3. REPRODUCIBILITY
# --------------------------------------------------

pl.seed_everything(42, workers=True)


# --------------------------------------------------
# 4. CALLBACKS
# --------------------------------------------------

early_stop_callback = EarlyStopping(
    monitor="val_loss",
    min_delta=0.00001,
    patience=7,
    verbose=True,
    mode="min",
)


checkpoint_callback = ModelCheckpoint(
    dirpath=MODEL_DIR,

    filename="best-tft-relative-{epoch:02d}-{val_loss:.6f}",

    monitor="val_loss",

    mode="min",

    save_top_k=1,
)


lr_logger = LearningRateMonitor(
    logging_interval="epoch"
)


# --------------------------------------------------
# 5. CREATE TFT MODEL
# --------------------------------------------------

tft = TemporalFusionTransformer.from_dataset(
    training_dataset,

    learning_rate=LEARNING_RATE,

    hidden_size=HIDDEN_SIZE,

    attention_head_size=ATTENTION_HEAD_SIZE,

    dropout=DROPOUT,

    hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,

    loss=MAE(),

    log_interval=10,

    reduce_on_plateau_patience=3,
)


print("\nTFT RELATIVE FEATURE MODEL CREATED")

print(tft)


# --------------------------------------------------
# 6. TRAINER
# --------------------------------------------------

trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,

    accelerator="cpu",

    devices=1,

    gradient_clip_val=0.1,

    callbacks=[
        early_stop_callback,
        checkpoint_callback,
        lr_logger,
    ],

    default_root_dir=LOG_DIR,

    enable_model_summary=True,

    log_every_n_steps=10,

    deterministic=True,
)


# --------------------------------------------------
# 7. TRAIN MODEL
# --------------------------------------------------

print("\nSTARTING TFT RELATIVE FEATURE MODEL TRAINING")

trainer.fit(
    tft,

    train_dataloaders=train_loader,

    val_dataloaders=validation_loader,
)


# --------------------------------------------------
# 8. LOAD BEST CHECKPOINT
# --------------------------------------------------

print("\nTRAINING FINISHED")

print("\nBEST CHECKPOINT:")

print(checkpoint_callback.best_model_path)

print("\nBEST VALIDATION LOSS:")

print(checkpoint_callback.best_model_score)


if not checkpoint_callback.best_model_path:
    raise RuntimeError(
        "No model checkpoint was saved."
    )


best_tft = TemporalFusionTransformer.load_from_checkpoint(
    checkpoint_callback.best_model_path
)


print("\nBEST TFT RELATIVE MODEL LOADED SUCCESSFULLY")

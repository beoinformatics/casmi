"""Test-only driver for DiffMS with its published weights (run inside the DiffMS checkout, with
DiffMS and DiffMS/src on PYTHONPATH; called by scripts/diffms_pod.py).

The published end-to-end checkpoints are plain state dicts (no Lightning metadata), so
``general.test_only`` cannot load them; the README loads them with ``general.load_weights``,
but then spec2mol_main.py trains first. This driver does what spec2mol_main.main() does up to
the model, loads the weights with DiffMS's own load_weights (refusing to continue if model
parameters are missing), and runs only trainer.test(): the test step samples
``general.test_samples_to_generate`` molecules per spectrum into preds/*.pkl.

    python diffms_driver.py <DiffMS dir> <checkpoint> <n samples> [hydra overrides ...]

The MSG checkpoint needs the 'Large Model Default (MSG)' encoder sizes of
configs/model/model_default.yaml: model.encoder_hidden_dim=512 model.encoder_magma_modulo=2048.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    root, ckpt, n = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
    extra_overrides = sys.argv[4:]  # e.g. the MSG model's encoder sizes
    run = root / "outputs" / "casmi" / "run"  # dataset paths in the configs are ../../../data/...
    run.mkdir(parents=True, exist_ok=True)
    os.chdir(run)
    logging.basicConfig(level=logging.INFO)
    from hydra import compose, initialize_config_dir
    from pytorch_lightning import Trainer

    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                "dataset=msg",
                "general.wandb=disabled",
                "general.name=casmi_pilot",
                f"general.test_samples_to_generate={n}",
                "general.val_samples_to_generate=1",
                *extra_overrides,
            ],
        )
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    from src.analysis.visualization import MolecularVisualization
    from src.datasets import spec2mol_dataset
    from src.diffusion.extra_features import DummyExtraFeatures, ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete

    datamodule = spec2mol_dataset.Spec2MolDataModule(cfg)
    infos = spec2mol_dataset.Spec2MolDatasetInfos(datamodule, cfg)
    domain = ExtraMolecularFeatures(dataset_infos=infos)
    extra = (
        ExtraFeatures(cfg.model.extra_features, dataset_info=infos)
        if cfg.model.extra_features is not None
        else DummyExtraFeatures()
    )
    infos.compute_input_output_dims(
        datamodule=datamodule, extra_features=extra, domain_features=domain
    )
    kwargs = {
        "dataset_infos": infos,
        "train_metrics": TrainMolecularMetricsDiscrete(infos),
        "visualization_tools": MolecularVisualization(cfg.dataset.remove_h, dataset_infos=infos),
        "extra_features": extra,
        "domain_features": domain,
    }
    os.makedirs("preds", exist_ok=True)
    model = Spec2MolDenoisingDiffusion(cfg=cfg, **kwargs)
    state = torch.load(ckpt, map_location="cpu")
    state = state.get("state_dict", state)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    shape = [k for k in own if k in state and state[k].shape != own[k].shape]
    # a model.diffusion_steps override (speed test) changes only the noise-schedule buffers, which
    # the model recomputes from the step count; keep the recomputed ones, everything else strict
    resched = [k for k in shape if k.startswith("noise_schedule.")]
    if resched and any(o.startswith("model.diffusion_steps=") for o in extra_overrides):
        print(f"noise schedule recomputed for the step override: {resched}", flush=True)
        shape = [k for k in shape if k not in resched]
        state = {k: (own[k] if k in resched else v) for k, v in state.items()}
    print(
        f"weights: {len(own)} model tensors, missing {len(missing)}, unexpected {len(unexpected)}, "
        f"shape mismatches {len(shape)}",
        flush=True,
    )
    if missing or shape:
        print("missing:", missing[:20], "shape:", shape[:20], flush=True)
        raise SystemExit("checkpoint does not match the model configuration")
    model.load_state_dict({k: v for k, v in state.items() if k in own}, strict=True)
    use_gpu = torch.cuda.is_available()
    trainer = Trainer(accelerator="gpu" if use_gpu else "cpu", devices=1, logger=False)
    trainer.test(model, datamodule=datamodule)
    print(f"preds in {run / 'preds'}", flush=True)


if __name__ == "__main__":
    main()

"""PPO must release minibatch tensors even between Python GC collections."""

import gc
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref

from hydra import compose, initialize_config_dir
import torch

from gear_sonic.trl.trainer.ppo_trainer import TRLPPOTrainer


class PPOTensorLifetimeTest(unittest.TestCase):
    def setUp(self):
        self.gc_enabled = gc.isenabled()
        gc.disable()

    def tearDown(self):
        gc.collect()
        if self.gc_enabled:
            gc.enable()

    def trainer(self, experiment, coefficient):
        overrides = [f"+exp=manager/universal_token/all_modes/{experiment}"]
        if coefficient is not None:
            overrides.append(f"++algo.config.ppo_loss_coef={coefficient}")
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(config_dir=str(root / "gear_sonic/config"), version_base="1.1"):
            config = compose(config_name="base", overrides=overrides).algo.config
        return SimpleNamespace(
            config=config,
            compute_imgaug_bc_loss=False,
            use_symmetry=False,
            _compute_ppo_loss=lambda *_: {"ppo_loss": torch.tensor(2.0)},
            args=SimpleNamespace(num_ppo_epochs=1, num_mini_batches=1, num_micro_batches=1),
            accelerator=SimpleNamespace(device="cpu"),
        )

    def test_loss_releases_inputs_and_preserves_weight(self):
        for experiment in ("sonic_r1_v1_1_finetune", "sonic_v1_1"):
            for coefficient in (None, 0.25):
                with self.subTest(experiment=experiment, coefficient=coefficient):
                    trainer = self.trainer(experiment, coefficient)
                    inputs = {"sentinel": torch.zeros(4)}
                    reference = weakref.ref(inputs["sentinel"])
                    result = TRLPPOTrainer._compute_loss(trainer, inputs, {})
                    self.assertEqual(result["loss"].item(), 2 * (1 if coefficient is None else coefficient))
                    del inputs, result
                    self.assertIsNone(reference(), "Loss calculation retained a minibatch tensor")

    def test_stats_release_inputs_and_preserve_weight(self):
        for experiment in ("sonic_r1_v1_1_finetune", "sonic_v1_1"):
            for coefficient in (None, 0.25):
                with self.subTest(experiment=experiment, coefficient=coefficient):
                    trainer = self.trainer(experiment, coefficient)
                    TRLPPOTrainer._register_stats_buffer(trainer)
                    names = (
                        "local_kl_mean",
                        "pg_losses",
                        "pg_losses2",
                        "pg_loss",
                        "vf_loss",
                        "entropy_loss",
                        "ppo_loss",
                        "ratio",
                        "vf_clipfrac",
                    )
                    losses = {"ppo_loss_dict": {name: torch.full((2,), 2.0) for name in names}}
                    for name in ("local_kl_mean", "pg_loss", "vf_loss", "entropy_loss", "ppo_loss", "vf_clipfrac"):
                        losses["ppo_loss_dict"][name] = torch.tensor(2.0)
                    inputs = {
                        "sentinel": torch.zeros(4),
                        "mb_padding_mask": torch.zeros(2, dtype=torch.bool),
                        "micro_batch_inds": torch.arange(2),
                        "mb_advantage": torch.ones(2),
                    }
                    reference = weakref.ref(inputs["sentinel"])
                    with torch.no_grad():
                        TRLPPOTrainer._update_stats_buffer(trainer, 0, 0, 0, losses, {}, inputs)
                    self.assertEqual(
                        trainer.weighted_ppo_loss_stats.item(), 2 * (1 if coefficient is None else coefficient)
                    )
                    del inputs, losses
                    self.assertIsNone(reference(), "Statistics calculation retained a minibatch tensor")


if __name__ == "__main__":
    unittest.main()

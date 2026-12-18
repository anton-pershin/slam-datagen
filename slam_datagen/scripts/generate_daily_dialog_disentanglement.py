from __future__ import annotations

import json

import hydra
from omegaconf import DictConfig

from slam_datagen.datasets.daily_dialog import (
    build_daily_dialog_disentanglement_dataset, load_daily_dialog_conversations,
    serialize_daily_dialog_thread, validate_daily_dialog_config,
    write_daily_dialog_disentanglement_dataset)
from slam_datagen.utils.common import get_config_path

CONFIG_NAME = "config_generate_daily_dialog_disentanglement"


def generate_daily_dialog_disentanglement(cfg: DictConfig) -> None:
    validate_daily_dialog_config(cfg)
    conversations = load_daily_dialog_conversations(
        source_dataset=cfg.source_dataset,
        source_revision=cfg.source_revision,
        source_split=cfg.source_split,
    )
    samples = build_daily_dialog_disentanglement_dataset(
        conversations=conversations,
        cfg=cfg,
    )

    output_path = write_daily_dialog_disentanglement_dataset(
        samples=samples,
        output_file=cfg.output_file,
    )
    print(f"Dataset written to {output_path}")

    preview_count = min(int(cfg.preview_samples), len(samples))
    if preview_count:
        print("Preview:")
        for sample in samples[:preview_count]:
            print(
                json.dumps(
                    serialize_daily_dialog_thread(sample),
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    hydra.main(
        config_path=str(get_config_path()),
        config_name=CONFIG_NAME,
        version_base="1.3",
    )(generate_daily_dialog_disentanglement)()

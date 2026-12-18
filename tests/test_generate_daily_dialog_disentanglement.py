from __future__ import annotations

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from slam_datagen.datasets.daily_dialog import DailyDialogConversation
from slam_datagen.scripts import generate_daily_dialog_disentanglement as script
from slam_datagen.utils.common import get_config_path


def _source_conversations() -> list[DailyDialogConversation]:
    return [
        DailyDialogConversation(
            source_id=f"train:{index}",
            messages=(f"Message {index}.0", f"Message {index}.1"),
        )
        for index in range(4)
    ]


def test_hydra_configuration_contains_approved_defaults() -> None:
    with initialize_config_dir(version_base="1.3", config_dir=str(get_config_path())):
        cfg = compose(config_name=script.CONFIG_NAME)

    assert cfg.source_dataset == "li2017dailydialog/daily_dialog"
    assert cfg.source_revision == "refs/convert/parquet"
    assert cfg.source_split == "train"
    assert cfg.random_seed == 1337
    assert cfg.min_turn_count == 10
    assert cfg.max_words_per_message == 500
    assert list(cfg.group_size_range) == [2, 3]
    assert cfg.preview_samples == 1
    assert "dataset_size" not in cfg
    assert cfg.output_file == (
        f"{cfg.result_dir}/daily_dialog_disentanglement_dataset.jsonl"
    )


def test_entry_point_plumbs_source_configuration_and_limits_previews(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversations = _source_conversations()
    load_calls: list[dict[str, str]] = []

    def fake_load(
        source_dataset: str, source_revision: str, source_split: str
    ) -> list[DailyDialogConversation]:
        load_calls.append(
            {
                "source_dataset": source_dataset,
                "source_revision": source_revision,
                "source_split": source_split,
            }
        )
        return conversations

    monkeypatch.setattr(script, "load_daily_dialog_conversations", fake_load)
    output_file = tmp_path / "nested" / "threads.jsonl"
    cfg = OmegaConf.create(
        {
            "source_dataset": "example/source",
            "source_revision": "refs/convert/parquet",
            "source_split": "validation",
            "random_seed": 17,
            "min_turn_count": 2,
            "max_words_per_message": 10,
            "group_size_range": [2, 2],
            "preview_samples": 1,
            "output_file": str(output_file),
        }
    )

    script.generate_daily_dialog_disentanglement(cfg)

    assert load_calls == [
        {
            "source_dataset": "example/source",
            "source_revision": "refs/convert/parquet",
            "source_split": "validation",
        }
    ]
    output_lines = output_file.read_text(encoding="utf-8").splitlines()
    assert len(output_lines) == 2
    for line in output_lines:
        sample = json.loads(line)
        assert len(sample["messages"]) == 4
        assert all(
            set(message) == {"text", "source_conversation_id", "person_id"}
            for message in sample["messages"]
        )

    stdout_lines = capsys.readouterr().out.splitlines()
    assert stdout_lines[0] == f"Dataset written to {output_file}"
    assert stdout_lines[1] == "Preview:"
    assert len(stdout_lines) == 3
    assert set(json.loads(stdout_lines[2])) == {"messages"}

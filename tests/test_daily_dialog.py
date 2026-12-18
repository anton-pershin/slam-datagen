from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from omegaconf import DictConfig, OmegaConf

from slam_datagen.datasets.daily_dialog import (
    DailyDialogConversation, DailyDialogMessage, DailyDialogThread,
    build_daily_dialog_disentanglement_dataset, conversations_from_rows,
    filter_daily_dialog_conversations, group_daily_dialog_conversations,
    interleave_daily_dialog_group, load_daily_dialog_conversations,
    serialize_daily_dialog_thread, write_daily_dialog_disentanglement_dataset)


def _conversation(
    index: int,
    messages: tuple[str, ...] | None = None,
) -> DailyDialogConversation:
    if messages is None:
        messages = (f"Message {index}.0", f"Message {index}.1")
    return DailyDialogConversation(source_id=f"train:{index}", messages=messages)


def _conversations(count: int) -> list[DailyDialogConversation]:
    return [_conversation(index) for index in range(count)]


def _config(random_seed: int = 7) -> DictConfig:
    return OmegaConf.create(
        {
            "random_seed": random_seed,
            "min_turn_count": 2,
            "max_words_per_message": 20,
            "group_size_range": [2, 3],
            "preview_samples": 1,
        }
    )


def test_conversations_from_rows_assigns_stable_source_ids() -> None:
    rows = [
        {"dialog": ["  Hello  there ", "How are you?"], "act": [1, 2]},
        {"dialog": ["Another conversation"]},
    ]

    conversations = conversations_from_rows(rows, source_split="validation")

    assert conversations == [
        DailyDialogConversation(
            source_id="validation:0",
            messages=("  Hello  there ", "How are you?"),
        ),
        DailyDialogConversation(
            source_id="validation:1", messages=("Another conversation",)
        ),
    ]


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"dialog": []},
        {"dialog": "not a sequence"},
        {"dialog": ["valid", 3]},
        "not a mapping",
    ],
)
def test_conversations_from_rows_rejects_malformed_rows(row: Any) -> None:
    with pytest.raises(ValueError, match="DailyDialog row 0"):
        conversations_from_rows([row], source_split="train")


def test_load_daily_dialog_conversations_uses_configured_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"dialog": ["Hello", "World"]}]
    load_dataset = MagicMock(return_value=rows)
    monkeypatch.setattr("slam_datagen.datasets.daily_dialog.load_dataset", load_dataset)

    conversations = load_daily_dialog_conversations(
        source_dataset="li2017dailydialog/daily_dialog",
        source_revision="refs/convert/parquet",
        source_split="test",
    )

    load_dataset.assert_called_once_with(
        "li2017dailydialog/daily_dialog",
        revision="refs/convert/parquet",
        split="test",
    )
    assert conversations[0].source_id == "test:0"


def test_loader_rejects_empty_split_before_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_dataset = MagicMock()
    monkeypatch.setattr("slam_datagen.datasets.daily_dialog.load_dataset", load_dataset)

    with pytest.raises(ValueError, match="source_split"):
        load_daily_dialog_conversations(
            source_dataset="li2017dailydialog/daily_dialog",
            source_revision="refs/convert/parquet",
            source_split="",
        )
    load_dataset.assert_not_called()


def test_selection_honors_inclusive_limits_and_additional_predicates() -> None:
    exact_limits = _conversation(0, ("one two", "  keep   spacing  "))
    too_short = _conversation(1, ("one two",))
    too_many_words = _conversation(2, ("one two", "one two three"))
    also_selected = _conversation(3, ("three four", "five six"))

    selected = filter_daily_dialog_conversations(
        [exact_limits, too_short, too_many_words, also_selected],
        min_turn_count=2,
        max_words_per_message=2,
    )
    assert selected == [exact_limits, also_selected]
    assert selected[0].messages[1] == "  keep   spacing  "

    selected_with_extra_condition = filter_daily_dialog_conversations(
        [exact_limits, too_short, too_many_words, also_selected],
        min_turn_count=2,
        max_words_per_message=2,
        additional_conditions=(
            lambda conversation: conversation.source_id != "train:0",
        ),
    )
    assert selected_with_extra_condition == [also_selected]


@pytest.mark.parametrize(
    ("count", "group_size_range", "expected_group_sizes"),
    [(7, (2, 2), [2, 2, 2]), (8, (3, 3), [3, 3])],
)
def test_grouping_uses_conversations_once_and_discards_final_remainder(
    count: int,
    group_size_range: tuple[int, int],
    expected_group_sizes: list[int],
) -> None:
    conversations = _conversations(count)

    groups = group_daily_dialog_conversations(
        conversations,
        group_size_range=group_size_range,
        rng=random.Random(13),
    )

    assert [len(group) for group in groups] == expected_group_sizes
    used_ids = [conversation.source_id for group in groups for conversation in group]
    assert len(used_ids) == len(set(used_ids))
    assert set(used_ids).issubset(
        {conversation.source_id for conversation in conversations}
    )


def test_grouping_with_configurable_range_has_seed_derived_output_size() -> None:
    groups = group_daily_dialog_conversations(
        _conversations(12), group_size_range=(2, 3), rng=random.Random(7)
    )

    assert all(2 <= len(group) <= 3 for group in groups)
    assert {len(group) for group in groups} == {2, 3}
    assert sum(len(group) for group in groups) in {11, 12}


@pytest.mark.parametrize("count", [0, 1])
def test_grouping_returns_empty_dataset_when_no_valid_group_exists(
    count: int,
) -> None:
    assert (
        group_daily_dialog_conversations(
            _conversations(count),
            group_size_range=(2, 3),
            rng=random.Random(7),
        )
        == []
    )


def test_interleaving_conserves_messages_order_and_dialogue_participants() -> None:
    conversations = (
        _conversation(0, ("A0", "A1", "A2")),
        _conversation(1, ("B0", "B1")),
        _conversation(2, ("C0", "C1")),
    )
    expected_person_pairs = (
        ("Person_A", "Person_B"),
        ("Person_A", "Person_B"),
        ("Person_A", "Person_B"),
    )

    thread = interleave_daily_dialog_group(conversations, rng=random.Random(19))

    assert len(thread.messages) == 7
    assert Counter(message.text for message in thread.messages) == Counter(
        text for conversation in conversations for text in conversation.messages
    )
    for conversation, person_pair in zip(conversations, expected_person_pairs):
        source_messages = [
            message
            for message in thread.messages
            if message.source_conversation_id == conversation.source_id
        ]
        assert [message.text for message in source_messages] == list(
            conversation.messages
        )
        assert [message.person_id for message in source_messages] == [
            person_pair[turn_index % 2]
            for turn_index in range(len(conversation.messages))
        ]
    assert all(
        message.source_conversation_id
        in {conversation.source_id for conversation in conversations}
        for message in thread.messages
    )


def test_person_ids_are_shared_by_all_conversations() -> None:
    conversations = tuple(_conversation(index) for index in range(14))

    thread = interleave_daily_dialog_group(conversations, rng=random.Random(5))

    assert {message.person_id for message in thread.messages} == {
        "Person_A",
        "Person_B",
    }
    for conversation in conversations:
        source_messages = [
            message
            for message in thread.messages
            if message.source_conversation_id == conversation.source_id
        ]
        assert [message.person_id for message in source_messages] == [
            "Person_A",
            "Person_B",
        ]


def test_builder_produces_labelled_threads_without_a_dataset_size() -> None:
    cfg = _config(random_seed=23)
    conversations = _conversations(9)
    conversations_by_id = {
        conversation.source_id: conversation for conversation in conversations
    }

    samples = build_daily_dialog_disentanglement_dataset(conversations, cfg)

    assert len(samples) == len(
        group_daily_dialog_conversations(conversations, (2, 3), random.Random(23))
    )
    sample_memberships: list[set[str]] = []
    for sample in samples:
        membership_ids = {message.source_conversation_id for message in sample.messages}
        assert 2 <= len(membership_ids) <= 3
        sample_memberships.append(membership_ids)
        for source_id in membership_ids:
            source_messages = [
                message.text
                for message in sample.messages
                if message.source_conversation_id == source_id
            ]
            assert source_messages == list(conversations_by_id[source_id].messages)

    all_memberships = [
        source_id
        for membership_ids in sample_memberships
        for source_id in membership_ids
    ]
    assert len(all_memberships) == len(set(all_memberships))


def test_same_seed_reproduces_samples_and_serialized_bytes(tmp_path: Path) -> None:
    conversations = _conversations(10)
    cfg = _config(random_seed=31)

    first = build_daily_dialog_disentanglement_dataset(conversations, cfg)
    second = build_daily_dialog_disentanglement_dataset(conversations, cfg)
    assert first == second

    first_path = write_daily_dialog_disentanglement_dataset(
        first, tmp_path / "first.jsonl"
    )
    second_path = write_daily_dialog_disentanglement_dataset(
        second, tmp_path / "second.jsonl"
    )
    assert first_path.read_bytes() == second_path.read_bytes()

    different = build_daily_dialog_disentanglement_dataset(
        conversations, _config(random_seed=32)
    )
    assert [serialize_daily_dialog_thread(sample) for sample in first] != [
        serialize_daily_dialog_thread(sample) for sample in different
    ]


def test_writer_creates_parents_and_round_trips_documented_schema(
    tmp_path: Path,
) -> None:
    samples = [
        DailyDialogThread(
            messages=(
                DailyDialogMessage(
                    text=" Café  message ",
                    source_conversation_id="train:4",
                    person_id="Person_A",
                ),
                DailyDialogMessage(
                    text="Reply",
                    source_conversation_id="train:8",
                    person_id="Person_B",
                ),
            )
        )
    ]
    output_file = tmp_path / "missing" / "parents" / "dataset.jsonl"

    output_path = write_daily_dialog_disentanglement_dataset(samples, output_file)

    assert output_path == output_file
    assert output_path.is_file()
    raw_content = output_path.read_text(encoding="utf-8")
    assert " Café  message " in raw_content
    lines = raw_content.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "messages": [
            {
                "text": " Café  message ",
                "source_conversation_id": "train:4",
                "person_id": "Person_A",
            },
            {
                "text": "Reply",
                "source_conversation_id": "train:8",
                "person_id": "Person_B",
            },
        ]
    }


@pytest.mark.parametrize(
    "override",
    [
        {"min_turn_count": 0},
        {"max_words_per_message": 0},
        {"group_size_range": []},
        {"group_size_range": [2]},
        {"group_size_range": [0, 2]},
        {"group_size_range": [3, 2]},
        {"preview_samples": -1},
    ],
)
def test_builder_rejects_invalid_configuration(override: dict[str, Any]) -> None:
    cfg = _config()
    cfg.update(override)

    with pytest.raises(ValueError):
        build_daily_dialog_disentanglement_dataset(_conversations(4), cfg)

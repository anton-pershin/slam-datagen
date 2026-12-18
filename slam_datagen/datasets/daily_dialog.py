from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast

from datasets import load_dataset
from omegaconf import DictConfig, ListConfig


@dataclass(frozen=True)
class DailyDialogConversation:
    source_id: str
    messages: tuple[str, ...]


@dataclass(frozen=True)
class DailyDialogMessage:
    text: str
    source_conversation_id: str
    person_id: str


@dataclass(frozen=True)
class DailyDialogThread:
    messages: tuple[DailyDialogMessage, ...]


SelectionCondition = Callable[[DailyDialogConversation], bool]
ConversationGroup = tuple[DailyDialogConversation, ...]


def load_daily_dialog_conversations(
    source_dataset: str,
    source_revision: str,
    source_split: str,
) -> list[DailyDialogConversation]:
    """Load a DailyDialog Parquet revision and validate its source rows."""
    if not source_dataset:
        raise ValueError("source_dataset must not be empty")
    if not source_revision:
        raise ValueError("source_revision must not be empty")
    if not source_split:
        raise ValueError("source_split must not be empty")
    rows = load_dataset(
        source_dataset,
        revision=source_revision,
        split=source_split,
    )
    return conversations_from_rows(rows, source_split=source_split)


def conversations_from_rows(
    rows: Iterable[Mapping[str, Any]],
    source_split: str,
) -> list[DailyDialogConversation]:
    """Convert raw DailyDialog rows and retain stable split-and-index IDs."""
    if not source_split:
        raise ValueError("source_split must not be empty")

    conversations: list[DailyDialogConversation] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"DailyDialog row {index} must be a mapping")
        dialog = row.get("dialog")
        if isinstance(dialog, (str, bytes)) or not isinstance(dialog, Sequence):
            raise ValueError(
                f"DailyDialog row {index} must contain a dialog sequence of strings"
            )
        if not dialog:
            raise ValueError(f"DailyDialog row {index} must contain a non-empty dialog")
        if not all(isinstance(message, str) for message in dialog):
            raise ValueError(
                f"DailyDialog row {index} must contain only string messages"
            )
        conversations.append(
            DailyDialogConversation(
                source_id=f"{source_split}:{index}",
                messages=tuple(cast(str, message) for message in dialog),
            )
        )
    return conversations


def filter_daily_dialog_conversations(
    conversations: Iterable[DailyDialogConversation],
    min_turn_count: int,
    max_words_per_message: int,
    additional_conditions: Iterable[SelectionCondition] = (),
) -> list[DailyDialogConversation]:
    """Apply built-in and caller-supplied conversation selection predicates."""
    _validate_selection_limits(min_turn_count, max_words_per_message)
    conditions = (
        lambda conversation: len(conversation.messages) >= min_turn_count,
        lambda conversation: all(
            len(message.split()) <= max_words_per_message
            for message in conversation.messages
        ),
        *tuple(additional_conditions),
    )
    return [
        conversation
        for conversation in conversations
        if all(condition(conversation) for condition in conditions)
    ]


def group_daily_dialog_conversations(
    conversations: Iterable[DailyDialogConversation],
    group_size_range: Sequence[int] | ListConfig,
    rng: random.Random,
) -> list[ConversationGroup]:
    """Shuffle and partition conversations, leaving an undersized remainder unused."""
    min_group_size, max_group_size = _parse_group_size_range(group_size_range)
    shuffled = list(conversations)
    rng.shuffle(shuffled)

    groups: list[ConversationGroup] = []
    offset = 0
    while len(shuffled) - offset >= min_group_size:
        remaining = len(shuffled) - offset
        group_size = min(
            rng.randint(min_group_size, max_group_size),
            remaining,
        )
        groups.append(tuple(shuffled[offset : offset + group_size]))
        offset += group_size
    return groups


def interleave_daily_dialog_group(
    group: Sequence[DailyDialogConversation],
    rng: random.Random,
) -> DailyDialogThread:
    """Randomly merge a group while preserving each conversation's message order."""
    next_message_indices = [0] * len(group)
    messages: list[DailyDialogMessage] = []

    while True:
        active_indices = [
            index
            for index, conversation in enumerate(group)
            if next_message_indices[index] < len(conversation.messages)
        ]
        if not active_indices:
            break

        conversation_index = rng.choice(active_indices)
        conversation = group[conversation_index]
        message_index = next_message_indices[conversation_index]
        messages.append(
            DailyDialogMessage(
                text=conversation.messages[message_index],
                source_conversation_id=conversation.source_id,
                person_id=_artificial_person_id(
                    conversation_index=conversation_index,
                    turn_index=message_index,
                ),
            )
        )
        next_message_indices[conversation_index] += 1

    return DailyDialogThread(messages=tuple(messages))


def _artificial_person_id(conversation_index: int, turn_index: int) -> str:
    participant_index = 2 * conversation_index + turn_index % 2
    letters = ""
    remaining = participant_index
    while True:
        remaining, letter_index = divmod(remaining, 26)
        letters = chr(ord("A") + letter_index) + letters
        if remaining == 0:
            break
        remaining -= 1
    return f"Person_{letters}"


def build_daily_dialog_disentanglement_dataset(
    conversations: Iterable[DailyDialogConversation],
    cfg: DictConfig,
    additional_conditions: Iterable[SelectionCondition] = (),
) -> list[DailyDialogThread]:
    """Filter, group, and interleave conversations with local seeded randomness."""
    _validate_daily_dialog_config(cfg)
    rng = random.Random(cfg.random_seed)
    selected = filter_daily_dialog_conversations(
        conversations,
        min_turn_count=int(cfg.min_turn_count),
        max_words_per_message=int(cfg.max_words_per_message),
        additional_conditions=additional_conditions,
    )
    groups = group_daily_dialog_conversations(
        selected,
        group_size_range=cfg.group_size_range,
        rng=rng,
    )
    return [interleave_daily_dialog_group(group, rng=rng) for group in groups]


def serialize_daily_dialog_thread(
    sample: DailyDialogThread,
) -> dict[str, list[dict[str, str]]]:
    """Convert one thread to its documented JSON-compatible schema."""
    return {
        "messages": [
            {
                "text": message.text,
                "source_conversation_id": message.source_conversation_id,
                "person_id": message.person_id,
            }
            for message in sample.messages
        ]
    }


def write_daily_dialog_disentanglement_dataset(
    samples: Iterable[DailyDialogThread],
    output_file: str | Path,
) -> Path:
    """Write one interleaved thread per UTF-8 JSONL line."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            payload = serialize_daily_dialog_thread(sample)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return output_path


def validate_daily_dialog_config(cfg: DictConfig) -> None:
    """Validate all generation and preview limits before source loading."""
    _validate_daily_dialog_config(cfg)


def _validate_daily_dialog_config(cfg: DictConfig) -> None:
    _validate_selection_limits(int(cfg.min_turn_count), int(cfg.max_words_per_message))
    _parse_group_size_range(cfg.group_size_range)
    preview_samples = int(getattr(cfg, "preview_samples", 0))
    if preview_samples < 0:
        raise ValueError("preview_samples must be non-negative")


def _validate_selection_limits(
    min_turn_count: int,
    max_words_per_message: int,
) -> None:
    if min_turn_count <= 0:
        raise ValueError("min_turn_count must be positive")
    if max_words_per_message <= 0:
        raise ValueError("max_words_per_message must be positive")


def _parse_group_size_range(group_size_range: Any) -> tuple[int, int]:
    if not isinstance(group_size_range, (list, tuple, ListConfig)):
        raise ValueError("group_size_range must be a two-element sequence")
    if len(group_size_range) != 2:
        raise ValueError("group_size_range must be a two-element sequence")

    min_group_size = int(group_size_range[0])
    max_group_size = int(group_size_range[1])
    if min_group_size <= 0:
        raise ValueError("group_size_range minimum must be positive")
    if max_group_size < min_group_size:
        raise ValueError("group_size_range maximum must be at least its minimum")
    return min_group_size, max_group_size

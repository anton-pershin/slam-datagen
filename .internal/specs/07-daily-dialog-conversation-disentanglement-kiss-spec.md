## DailyDialog conversation disentanglement

### 1. Requirement analysis

The requirements implement [issue #7](https://github.com/anton-pershin/slam-datagen/issues/7) and the decisions recorded in the [linked investigation](../investigations/daily-dialog-conversation-disentanglement.md).

- **R1 — Source input.** Load one configured DailyDialog split from the explicit Hugging Face Parquet conversion. The initial source is `li2017dailydialog/daily_dialog`, revision `refs/convert/parquet`, split `train`. Give row `N` the stable source ID `<split>:<N>`. Require every source row to contain a non-empty `dialog` sequence of strings. Ignore dialogue-act and emotion fields.
- **R2 — Extensible selection.** Apply a sequence of conversation predicates. The initial predicates keep conversations with at least `min_turn_count` messages and with no message above `max_words_per_message`. The defaults are 10 and 500. Count words with `str.split()`. Additional predicates must be accepted by the selection flow without changes to grouping or interleaving.
- **R3 — Seeded grouping.** Shuffle the selected conversations with a local generator initialized from `random_seed`. Form groups whose sizes come from the inclusive `group_size_range`, initially `[2, 3]`. Use every selected conversation at most once. Do not expose `dataset_size`; the source rows, selection rules, group sizes, and seed determine the number of samples.
- **R4 — Final remainder.** Stop grouping when fewer than the minimum group size remain. Leave that remainder unused and emit no invalid group. If no valid group can be formed, return an empty dataset.
- **R5 — Order-preserving interleaving.** For each group, repeatedly choose a conversation with remaining messages and append its next message. Preserve each source conversation's relative message order and emit every message in every formed group exactly once. Do not impose round-robin order or an adjacent-label constraint.
- **R6 — Labels and schema.** Represent each dataset sample as one interleaved thread. Its JSON object has a `messages` list. Every message object has `text`, `source_conversation_id`, and `person_id` string fields. The source ID is the target conversation-membership label and identifies the source split and row. Within each thread, give every source conversation a distinct pair of artificial person IDs and alternate that pair by the original zero-based turn index. Use `Person_A` and `Person_B` for the first conversation in a group, `Person_C` and `Person_D` for the second, and `Person_E` and `Person_F` for the third. Continue with `Person_AA`, `Person_AB`, and so on for larger configured groups. Person IDs are local to a thread and do not affect random choices.
- **R7 — Reproducibility.** Given identical source rows in identical order, identical resolved configuration, and the same seed, produce identical samples and byte-identical JSONL. Do not use global random state.
- **R8 — Persistence and entry point.** Provide a thin Hydra script, a matching configuration, and a dataset-specific writer. Write UTF-8 JSONL to `${result_dir}/daily_dialog_disentanglement_dataset.jsonl`, create missing parent directories, return and print the output path, and print up to `preview_samples` JSON previews. Update the README and project dependency declarations.
- **R9 — Input validation and isolation.** Raise descriptive errors for invalid local limits and malformed source rows. Keep network loading outside the construction functions. Automated tests use in-memory rows or test doubles and never download DailyDialog.

Expected behavior variants:

- **B1.** A turn count equal to the minimum and a word count equal to the maximum are accepted. A conversation with one over-limit message is rejected as a whole.
- **B2.** A group size equal to either range endpoint is valid. A range with other than two elements, a minimum below 1, or a maximum below the minimum is invalid.
- **B3.** `min_turn_count` and `max_words_per_message` must be positive. `preview_samples` must be non-negative.
- **B4.** No selected conversations, too few conversations for one group, and an undersized final remainder are valid empty or partial-input cases, not errors.
- **B5.** A suitable multi-group fixture produces different output with different seeds. The contract does not require every seed pair to differ for every input.
- **B6.** Source IDs remain stable across filtering and shuffling. Output text is not stripped or otherwise rewritten.
- **B7.** Person IDs depend only on a conversation's position in its formed group and a message's original turn index. Interleaving does not change them, and different conversations in one thread have disjoint person-ID pairs.

### 2. Tests

- **T1 — Source conversion (R1, R9).** Convert in-memory rows to conversations, verify stable split-and-index IDs and message preservation, and verify descriptive errors for missing, empty, or malformed dialogs.
- **T2 — Selection (R2, B1, B6).** Cover both inclusive limits, whole-conversation rejection, exact text preservation, and an additional caller-supplied predicate.
- **T3 — Grouping and remainder (R3, R4, B2, B4).** Cover both group-size endpoints, derived sample count, no source-conversation reuse, an unused final remainder, and inputs that yield no group.
- **T4 — Interleaving (R5, R6, B7).** Verify exact message conservation, correct source and person labels, source-order preservation, alternating person pairs, disjoint pairs within a thread, and double-letter IDs for larger groups.
- **T5 — Reproducibility (R7, B5).** Repeat generation with identical inputs and configuration and compare samples and serialized bytes. Verify that two suitable seeds produce different output.
- **T6 — Persistence (R6, R8).** Write to a temporary path with missing parents, verify the returned path and line count, and check that JSONL round-trips to the documented schema without data loss.
- **T7 — Configuration and orchestration (R1, R8).** Check the committed defaults and output interpolation. Invoke the entry point with a mocked loader and verify that resolved settings reach construction, the writer receives the configured output path, and the preview limit is respected.
- **T8 — Configuration validation (R9, B2, B3).** Cover invalid selection limits, malformed group-size ranges, and negative preview size.
- **T9 — Regression checks.** Run the complete pytest suite and Black, isort, pylint, and mypy. Run a source-loading smoke check outside the automated suite to confirm the configured Parquet source.

### 3. High-level solution design

The change adds the highlighted producer, transformer, consumer, and orchestrator instances to the constitution pipeline. Dataset rules remain outside the entry point.

```mermaid
flowchart LR
  O["Dataset generation orchestrator<br/>New DailyDialog Hydra script"]
  P["Producer<br/>New Parquet loader and source-row conversion"]
  T["Transformer chain<br/>New selection, grouping, and interleaving"]
  C["Consumer<br/>New DailyDialog JSONL writer"]

  O -->|"resolved configuration"| P
  O -->|"resolved configuration"| T
  O -->|"resolved configuration"| C
  P -->|"source conversations"| T
  T -->|"interleaved threads"| C
  C -->|"output path"| O

  style O fill:#fff2cc,stroke:#d6b656
  style P fill:#d5e8d4,stroke:#82b366
  style T fill:#d5e8d4,stroke:#82b366
  style C fill:#d5e8d4,stroke:#82b366
```

At component level, selection is a predicate chain, while grouping and interleaving are separate pure operations over immutable conversation data. The loader is the only component that calls Hugging Face. A single local `random.Random` instance controls shuffling, group sizes, and interleaving.

```mermaid
flowchart LR
  Rows["Parquet rows"] --> Convert["Validate rows and assign source IDs"]
  Convert --> Predicates["Minimum-turn, maximum-word,<br/>and additional predicates"]
  Predicates --> Shuffle["Seeded shuffle"]
  Shuffle --> Groups["Seeded groups within range"]
  Groups --> Merge["Seeded order-preserving interleaving"]
  Merge --> Samples["Thread samples with source and person IDs"]
  Samples --> Jsonl["JSONL consumer"]
```

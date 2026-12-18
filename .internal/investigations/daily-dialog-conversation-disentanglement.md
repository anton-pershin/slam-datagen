## DailyDialog conversation disentanglement

**Status**: active

### Objective

Define and implement the reproducible DailyDialog generator requested in [issue #7](https://github.com/anton-pershin/slam-datagen/issues/7). The objective supports constitution requirements FR1, FR2, FR3, and NFR1 without changing existing dataset generators.

### Current constraints

- Follow the producer-transformer-consumer pipeline in `../constitution-spec.md`.
- Filter by minimum turn count and maximum words per message. The confirmed defaults are 10 and 500.
- Support additional selection predicates without changing the grouping flow.
- Use each source conversation at most once and form seeded random groups of 2 or 3 conversations by default.
- Do not add a `dataset_size` setting. The source rows, filters, group-size range, and seed determine the output size.
- Preserve message order within every source conversation and attach its source ID to every output message.
- Give each source conversation in a thread a distinct pair of artificial person IDs and alternate that pair by original turn index.
- Write JSONL through the usual Hydra script entry point. Tests must not download the live dataset.

### Current state

At baseline commit `00e634f`, the repository had generators for human messages and merge-quality samples, but no DailyDialog loader or conversation-disentanglement generator. The linked branch now implements the agreed contract. Source-loading and full-generation smoke checks confirmed the Parquet loading call, source schema, output invariants, and reproducibility.

### Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Baseline commit `00e634f` | Local pytest and static checks; no validation subproject | Python 3.12.13 virtual environment under the assigned worktree | No DailyDialog implementation |
| C2 | Review revision after `d257246`, adding artificial person IDs | Local pytest, static checks, and real-source comparison with C1 output | Same Python 3.12.13 environment and DailyDialog source | Generator output at `d257246` |

### Current understanding

#### Supported by evidence

- Existing generators separate dataset construction, JSONL writing, and Hydra entry points.
- The [DailyDialog dataset card](https://huggingface.co/datasets/daily_dialog) defines an ordered `dialog` string list for every source row.
- The canonical Hugging Face repository is `li2017dailydialog/daily_dialog`. Its main revision has a legacy loading script, while `refs/convert/parquet` has generated Parquet files for train, validation, and test.
- The maintainer approved one JSONL sample per interleaved thread, whitespace word counting, source-conversation IDs as labels, seeded random interleaving, and Parquet input with an explicit revision.
- The maintainer removed the direct dataset-size target and confirmed defaults of 10 turns, 500 words per message, and groups of 2 or 3 conversations.
- During [PR #8 review](https://github.com/anton-pershin/slam-datagen/pull/8), the maintainer requested an artificial person ID on every message. The revised implementation gives each source conversation a distinct, alternating person pair within its thread.

#### Tentative or unresolved

- No source-format questions remain. Implementation results and any review findings will be recorded during the linked spec implementation.

### Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | Reuse existing project conventions | C1 | `merge_quality.py`, `human_messages.py`, their scripts, and their configurations show separate construction, writing, and orchestration. | Use a DailyDialog-specific module and a thin Hydra script. Do not modify existing generators. |
| E2 | Select a source format | C1 | The [source repository metadata](https://huggingface.co/api/datasets/li2017dailydialog/daily_dialog) and conversion tree expose script-based main data and generated Parquet data. | Prefer the explicit Parquet conversion to avoid legacy script execution. |
| E3 | Define dataset size and source reuse | C1 | The maintainer clarified these points in [the issue discussion](https://github.com/anton-pershin/slam-datagen/issues/7#issuecomment-7828709307). | Derive the output size from the other rules. Use each source conversation at most once and leave an undersized final remainder unused. |
| E4 | Check the Parquet loading call | C1 | With `datasets` 5.2.0, `load_dataset("li2017dailydialog/daily_dialog", revision="refs/convert/parquet", split="train")` returned 11,118 rows with `dialog`, `act`, and `emotion` columns. The first dialog contained ordered strings. | Use this repository, revision, and split call in the isolated loader. Keep live loading out of pytest. |
| E5 | Check the complete generator against the real source | C1 | Two Hydra runs with seed 1337 produced byte-identical output with SHA-256 `7369c34070490a2cf595cb5710b429e9bae42c68cb040f223a42423b817e3476`. Each output had 1,417 threads, 44,678 messages, and 3,553 source conversations. Independent checks confirmed group sizes, no conversation reuse, exact source-message order, and source labels. | Keep the implementation and record the summary in the PR. The generated files remain under the ignored `hydra/` directory and are not repository artifacts. |
| E6 | Add explicit dialogue participants during review | C2 | The revised 31-test suite passes. Two new real-source runs are byte-identical with SHA-256 `983f09474d436d21dd98c8ba47c88db71404b9864d375d1ddd8e98a0b2f512ed`; counts are unchanged from E5. Every conversation has two alternating person IDs, pairs are disjoint within each thread, and all prior text, source-label, grouping, and interleaving sequences match E5 exactly. | Add `person_id` without consuming randomness. Use unique pairs per source conversation so each interleaved dialogue has explicit participants. |

### Next candidates

- [x] Verify the Parquet loading call and source row schema without adding a network dependency to tests.
- [x] Implement the linked KISS spec with small in-memory fixtures.
- [ ] Complete the PR review loop and resolve any review findings.

### Linked specs

- [07 DailyDialog conversation disentanglement KISS spec](../specs/07-daily-dialog-conversation-disentanglement-kiss-spec.md) defines the implementation and its test contract.

## slam-datagen constitution spec

### 1. Executive summary

#### 1.1. Project description 

slam-datagen is a configurable data-generation library for LLMs and other foundational models. It provides reproducible scripts for generating structured datasets. Generated datasets are persisted in a suitable format under configurable result directories, with previews for immediate sanity checks. The library is a part of the `slam` ecosystem.

#### 1.2. Project motivation

The project provides reusable, configurable dataset generation for model development and evaluation without repeatedly implementing ad hoc generation scripts. Centralizing generation logic and configuration makes datasets easier to reproduce, inspect, and extend.

#### 1.3. Implementation repos

- `https://github.com/anton-pershin/slam-datagen` — management repo and the only implementation repo.

#### 1.4. Architecture type

Pipeline architecture.

#### 1.5. Execution mode

Manual.

### 2. Requirement analysis

#### 2.1. Functional requirements

- **FR1 — Dataset generation.** The library shall generate the configured number of samples for a requested dataset. Every sample shall satisfy that dataset's documented schema, content rules, and internal consistency requirements, using local generators or external generative services as required by the dataset.
- **FR2 — Configurable behavior.** Dataset-specific generation parameters, dataset size, random seed, output location, and preview size shall be configurable without changing generation code.
- **FR3 — Dataset persistence.** Generators shall serialize every sample in the dataset's documented output format, create missing output directories, and report the resulting output path. Serialization shall preserve all sample data required to reconstruct the documented schema.

#### 2.2. Non-functional requirements

- **NFR1 — Reproducibility.** Given identical configurations and identical external service responses, repeated generation shall produce identical datasets. All local pseudo-random choices shall be derived from explicitly seeded random generators.
- **NFR2 — Input validation and failure reporting.** Invalid local configuration values and empty or malformed external generation responses shall raise descriptive errors rather than silently producing incomplete datasets. External service failures shall remain visible to the caller.

#### 2.3. Preferences

- **P1 — Entry points and configuration.** Provide a command-line generation script and corresponding Hydra configuration for each dataset. Use Hydra and OmegaConf for composition, interpolation, and command-line overrides; keep user-specific settings in `config/user_settings/user_settings.yaml`.
- **P2 — Implementation libraries.** Prefer Faker for synthetic personal data and `pydantic-ai` for LLM integration.
- **P3 — Project conventions.** Place generation entry points in `slam_datagen/scripts/`, reusable generation logic in domain-focused library modules, and script configurations in `config/`.
- **P4 — Output format.** Use JSONL for generated datasets unless another format is explicitly requested.
- **P5 — Development tooling.** Use pytest for tests and Black, isort, pylint, and mypy for formatting and static checks.
- **P6 — Shared ecosystem functionality.** Reuse generalized components from `slam-core` where available. Functionality more general than dataset generation shall be requested from `slam-core` rather than implemented in `slam-datagen`.
- **P7 — Generation previews.** Generators should print up to the configured number of sample previews without changing the generated dataset.
- **P8 — Observability.** Use standard Python logging for operational events and errors, with logging configured through Hydra.
- **P9 — Testability and extensibility.** Separate dataset construction from entry points, persistence, and external services. Adding a dataset should not require modifying unrelated dataset generators. Cover core generation behavior with automated tests that replace external services with test doubles, and use Python type hints.
- **P10 — Configuration and credential safety.** Isolate user-specific paths and credentials from shared configuration and documentation. Do not commit real sensitive values to the repository or include them in generated datasets or previews.

### 3. Acceptance criteria

Acceptance is determined by the project's automated test suite, invoked with `pytest` from the repository root. Tests shall use small fixtures and test doubles instead of live external services. An implementation is accepted when the complete suite passes and includes the following checks:

- **AC1 — Generation contract (FR1).** For each dataset generator, tests shall verify the configured sample count, documented sample schema, content rules, and internal consistency requirements.
- **AC2 — Configurable behavior (FR2).** Tests shall verify that supported configuration values, including dataset-specific parameters, dataset size, random seed, output location, and preview size, reach the generator without code changes.
- **AC3 — Persistence (FR3).** Tests shall write datasets to temporary paths, including paths with missing parent directories, and verify the reported output path, serialized sample count, and round-trip preservation of the documented sample schema and data.
- **AC4 — Reproducibility (NFR1).** Tests shall repeat generation with identical configurations and identical test-double responses and verify identical datasets. Tests shall also verify that local random choices change appropriately when the configured seed changes.
- **AC5 — Validation and failure reporting (NFR2).** Tests shall verify descriptive errors for invalid local configuration and empty or malformed external generation responses, and verify that external service failures are not silently suppressed.

### 4. Overall solution design

#### 4.1. High-level design

Each dataset generator is an instance of the following pipeline. The transformer chain may be empty, in which case the sample pipe connects the producer directly to the consumer. Dataset-specific rules belong to filters; the orchestrator only constructs and runs the pipeline.

```mermaid
flowchart LR
  O["Dataset generation orchestrator"]
  P["Producer<br/>Dataset-specific sample generation"]
  T["Transformer chain<br/>Optional dataset-specific transformations"]
  C["Consumer<br/>Dataset serializer"]

  O -->|"resolved configuration"| P
  O -->|"resolved configuration"| T
  O -->|"resolved configuration"| C
  P -->|"sample pipe"| T
  T -->|"sample pipe"| C
  C -->|"output path"| O
```

Calls to external generative services are encapsulated within the producer or a transformer. All sample and result pipes are unidirectional, and filters do not communicate through shared mutable state.

#### 4.2. Core components

- **Dataset generation orchestrator.** A dataset-specific entry point that resolves configuration, constructs the required filters and pipes, runs them in order, and reports the output path. It contains no dataset-generation or serialization rules.
- **Producer.** The source filter that creates samples according to the dataset schema, content rules, size, and seed. It encapsulates local data generators and any external generative services needed to produce the initial samples.
- **Transformer chain.** Zero or more independent filters that perform dataset-specific sample transformations. Each transformer receives samples from its input pipe and emits transformed samples to its output pipe without changing unrelated generators.
- **Consumer.** The terminal filter that serializes samples in the documented output format, creates missing output directories, and returns the output path.
- **Configuration pipe.** Delivers resolved, read-only configuration from the orchestrator to each filter.
- **Sample pipe.** Transfers samples from the producer through the transformer chain to the consumer. It defines the stream boundary between filters and keeps their implementations decoupled.
- **Result pipe.** Returns persistence results, including the output path, from the consumer to the orchestrator.



## Terminology

### General

| Term | Definition |
|------|------------|
| Dataset | A collection of samples generated according to one documented schema and one set of content and consistency rules. |
| Dataset sample | One item in a dataset, containing all fields required by that dataset's schema. |
| Dataset schema | The documented structure, field types, and serialization contract that every sample of a dataset must satisfy. |
| Dataset generator | The implementation of a dataset-generation pipeline, including its dataset-specific filters and configuration. |
| External generative service | A service outside `slam-datagen`, such as an LLM provider, that produces content used by a dataset generator. |
| Test double | A controlled test replacement for an external service or other dependency, used to provide predetermined responses without live external calls. |
| slam-core | The `slam` ecosystem library that owns generalized components shared beyond the dataset-generation responsibilities of `slam-datagen`. |

### Pipeline components

| Term | Definition |
|------|------------|
| Dataset generation orchestrator | A dataset-specific entry point that resolves configuration, constructs and runs filters and pipes, and reports the output path without implementing generation or serialization rules. |
| Filter | A pipeline component that produces, transforms, or consumes samples. |
| Producer | The source filter that creates initial dataset samples using local generators or external generative services. |
| Transformer chain | Zero or more filters that receive samples, apply dataset-specific transformations, and emit the transformed samples. |
| Consumer | The terminal filter that serializes samples, creates missing output directories, and returns the output path. |

### Pipes

| Term | Definition |
|------|------------|
| Configuration pipe | A unidirectional connection that delivers resolved, read-only configuration from the orchestrator to a filter. |
| Sample pipe | A unidirectional connection that transfers samples from the producer through the transformer chain to the consumer. |
| Result pipe | A unidirectional connection that returns persistence results, including the output path, from the consumer to the orchestrator. |

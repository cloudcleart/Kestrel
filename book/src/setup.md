# Setting Up the Environment

To follow this course, you need a Mac with Apple silicon. The project uses PDM for dependency and environment management.

## Install PDM

Follow the [official installation guide](https://pdm-project.org/en/latest/) to install PDM.

## Clone the Repository

```bash
git clone https://github.com/skyzh/tiny-llm
```

The repository is organized as follows:

```
src/tiny_llm/ -- your implementation
src/tiny_llm_ref/ -- the reference implementation
tests/ -- unit tests for your implementation
tests_refsol/ -- unit tests for the reference implementation
book/ -- the book source
```

Reference implementations are available if you get stuck during the course.

## Install Dependencies

```bash
cd tiny-llm
# This creates a virtual environment and installs all dependencies.
pdm install -v
```

## Check the Installation

```bash
pdm run check-installation
pdm run test --week 1 --day 1
```

## Run Unit Tests

Tests live under `tests/` and are grouped by code layer. Run the full suite,
focus on one layer, or select the tests linked to a course chapter:

```bash
pdm run test
pdm run pytest tests/runtime
pdm run test --week 3 --day 7
```

To filter a chapter's tests by name, add pytest arguments after `--`:

```bash
pdm run test --week 1 --day 3 -- -k task_2
```

Week 4 runs the selected day and all earlier days in that week.

## Download the Model Parameters

We use the official 4-bit Qwen3 MLX model files. The default model is `Qwen/Qwen3-0.6B-MLX-4bit`, which is small enough
for the dequantized Python implementation in Week 1. If your device has more memory, you can also try larger Qwen3 models.

Follow the [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli) to install the `hf`
command-line tool.

The model parameters are hosted on Hugging Face. After authenticating the CLI with your credentials, download them with:

```bash
hf auth login
hf download Qwen/Qwen3-0.6B-MLX-4bit
# Optional larger models:
hf download Qwen/Qwen3-1.7B-MLX-4bit
hf download Qwen/Qwen3-4B-MLX-4bit
```

Then, you can run:

```bash
pdm run main --solution ref --loader week1
```

The command should load the reference model and print generated text.

In Week 2, we will write C++ and Metal kernels. The required additional tools are covered at the end of Week 1.

{{#include copyright.md}}

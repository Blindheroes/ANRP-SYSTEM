# ANRP-SYSTEM

Automatic Number Plate Recognition (ANPR) system for parking lot surveillance. Processes 4K CCTV footage through a multi-stage pipeline: preprocessing, vehicle detection, tracking, and license plate OCR.

## Prerequisites

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) package manager

## Installation

```bash
# Create virtual environment
uv venv

# Install dependencies (including dev)
uv sync
```

## Usage

```bash
# Run the motion detection pipeline
uv run python app/main.py

# Run the video player prototype
uv run python app/pipeline/prototype.py
```

## Tests

```bash
uv run pytest
```

## Linting & Formatting

```bash
uv run ruff check .
uv run ruff format .
```
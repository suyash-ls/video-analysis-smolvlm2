# Video Object Analyzer (SmolVLM2 + MLX)

This project runs the **SmolVLM2** Video-Language Model locally on a MacBook Pro (Apple Silicon) to extract unique object lists from video files. It uses `uv` for package management and `mlx-vlm` for hardware acceleration.

## Prerequisites
- **MacBook with Apple Silicon** (M1/M2/M3)
- **uv** installed (see [docs.astral.sh/uv](https://docs.astral.sh/uv/))

## Setup Instructions

### 1. Initialize the Project
If you haven't already, create the project and set the Python version. 
*Note: We recommend Python 3.12 for maximum compatibility with ML/Science wheels.*

```bash
uv init
uv python pin 3.12

```

### 2. Install Dependencies

We need `mlx-vlm` for the model and `av` (PyAV) which is required by the processor to decode video frames.

```bash
uv add mlx-vlm
uv add av

```

### 3. Usage

1. **Place your video file** in this folder (e.g., `my_video.mp4`).
2. **Run the script** using `uv run`. You can pass the video filename as an argument.

```bash
uv run main.py my_video.mp4

```

**Note:** The first time you run this, it will download the model weights (~5GB for the 2.2B model) from Hugging Face. This is a one-time process.

## Troubleshooting

* **Out of Memory?** Edit `main.py` and change `MODEL_PATH` to `"HuggingFaceTB/SmolVLM2-500M-Video-Instruct"` for a smaller, faster model.
* **Python Version Error?**
If `uv sync` fails on Python 3.14, run `uv python pin 3.12` and try again.


### Final Check for your Environment
Since you already ran `uv add mlx-vlm`, you might be missing the video decoding library that the underlying transformers processor uses.

I recommend running this one additional command to ensure the video loads correctly:

```bash
uv add av

```

Now you can simply run:

```bash
uv run main.py your_video_filename.mp4

```

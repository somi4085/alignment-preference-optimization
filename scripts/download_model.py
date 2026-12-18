
import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_NAME = "openai-community/gpt2"

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "base_model"


def configure_logging() -> None:
    """Configure console logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_device(device: str) -> torch.device:
    """Validate and resolve the requested device."""

    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    try:
        resolved_device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid device: {device}"
        ) from exc

    if resolved_device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )

        if resolved_device.index is not None:
            if resolved_device.index >= torch.cuda.device_count():
                raise ValueError(
                    f"CUDA device index {resolved_device.index} "
                    "does not exist."
                )

    elif resolved_device.type != "cpu":
        raise ValueError(
            "Only CPU and CUDA devices are supported."
        )

    return resolved_device


def download_model(
    model_name: str = DEFAULT_MODEL_NAME,
    output_dir: Optional[str] = None,
    device: str = "auto",
    force_download: bool = False,
):
    """
    Download pretrained model and tokenizer.

    Saves both locally so future training scripts can load
    them without downloading the model again.
    """

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    if not isinstance(force_download, bool):
        raise TypeError("force_download must be a boolean.")

    resolved_device = resolve_device(device)

    model_dir = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_MODEL_DIR
    )

    if not model_dir.is_absolute():
        model_dir = PROJECT_ROOT / model_dir

    model_dir = model_dir.resolve()

    logging.info("Model: %s", model_name)
    logging.info("Output directory: %s", model_dir)
    logging.info("Selected device: %s", resolved_device)

    if model_dir.exists() and any(model_dir.iterdir()):

        if not force_download:
            logging.info(
                "Output directory already contains files."
            )
            logging.info(
                "Use --force-download to download again."
            )
            return model_dir

        logging.warning(
            "Force download enabled. Existing files may be overwritten."
        )

    model_dir.mkdir(parents=True, exist_ok=True)

    try:
        logging.info("Downloading tokenizer...")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            force_download=force_download,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        logging.info("Tokenizer downloaded successfully.")

        logging.info("Downloading pretrained model...")

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            force_download=force_download,
        )

        model.to(resolved_device)
        model.eval()

        logging.info("Model downloaded successfully.")

        logging.info("Saving tokenizer locally...")

        tokenizer.save_pretrained(model_dir)

        logging.info("Saving model locally...")

        model.save_pretrained(
            model_dir,
            safe_serialization=True,
        )

        logging.info(
            "Model and tokenizer saved successfully."
        )

        logging.info("Saved location: %s", model_dir)

        return model_dir

    except Exception:
        logging.exception(
            "Model download or saving failed."
        )
        raise


def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Download a Hugging Face pretrained causal LM."
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model ID.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Local directory to save the model.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, cuda, or cuda:index.",
    )

    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force downloading model files again.",
    )

    return parser.parse_args()


def main() -> int:
    """Script entry point."""

    configure_logging()

    args = parse_arguments()

    try:
        download_model(
            model_name=args.model_name,
            output_dir=args.output_dir,
            device=args.device,
            force_download=args.force_download,
        )

        logging.info("Download script completed.")
        return 0

    except Exception:
        logging.exception("Download script failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

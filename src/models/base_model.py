
from typing import Optional, Dict, Any, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class BaseModelError(Exception):
    """Base exception for base model operations."""


class ModelLoadError(BaseModelError):
    """Raised when the pretrained model cannot be loaded."""


class TokenizerLoadError(BaseModelError):
    """Raised when the tokenizer cannot be loaded."""


class GenerationError(BaseModelError):
    """Raised when text generation fails."""


class BaseModel:
    """
    Loads and manages a pretrained causal language model.

    Supports:
    - Hugging Face model loading
    - Tokenizer loading
    - CPU and CUDA device selection
    - Text generation
    - Model configuration access
    """

    def __init__(
        self,
        model_name: str = "openai-community/gpt2",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = False,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if not isinstance(trust_remote_code, bool):
            raise TypeError("trust_remote_code must be a boolean.")

        if torch_dtype is not None and not isinstance(torch_dtype, torch.dtype):
            raise TypeError("torch_dtype must be a torch.dtype or None.")

        self.model_name = model_name
        self.trust_remote_code = trust_remote_code
        self.torch_dtype = torch_dtype

        self.device = self._resolve_device(device)

        self.model = None
        self.tokenizer = None
        self.is_loaded = False

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is None:
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string or None.")

        try:
            resolved_device = torch.device(device)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"Invalid device: {device}") from exc

        if resolved_device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but CUDA is unavailable.")

        if resolved_device.type not in {"cpu", "cuda", "mps"}:
            raise ValueError(
                f"Unsupported device type: {resolved_device.type}"
            )

        if resolved_device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS device requested but MPS is unavailable.")

        return resolved_device

    def load_model(self) -> None:
        """Load the pretrained causal language model."""
        try:
            kwargs: Dict[str, Any] = {
                "trust_remote_code": self.trust_remote_code,
            }

            if self.torch_dtype is not None:
                kwargs["torch_dtype"] = self.torch_dtype

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **kwargs,
            )

            model.to(self.device)
            model.eval()

            self.model = model

        except Exception as exc:
            self.model = None
            self.is_loaded = False
            raise ModelLoadError(
                f"Failed to load model '{self.model_name}': {exc}"
            ) from exc

    def load_tokenizer(self) -> None:
        """Load the tokenizer associated with the pretrained model."""
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            self.tokenizer = tokenizer

        except Exception as exc:
            self.tokenizer = None
            self.is_loaded = False
            raise TokenizerLoadError(
                f"Failed to load tokenizer '{self.model_name}': {exc}"
            ) from exc

    def load(self) -> "BaseModel":
        """Load both model and tokenizer."""
        self.is_loaded = False

        self.load_model()
        self.load_tokenizer()

        self.is_loaded = True
        return self

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = False,
        num_return_sequences: int = 1,
    ) -> Union[str, list]:
        """
        Generate text from a prompt.

        Returns a string for one sequence, or a list of strings
        when multiple sequences are requested.
        """
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise GenerationError(
                "Model and tokenizer must be loaded before generation."
            )

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        if (
            not isinstance(num_return_sequences, int)
            or isinstance(num_return_sequences, bool)
            or num_return_sequences <= 0
        ):
            raise ValueError(
                "num_return_sequences must be a positive integer."
            )

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or temperature <= 0
        ):
            raise ValueError("temperature must be greater than zero.")

        if (
            not isinstance(top_p, (int, float))
            or isinstance(top_p, bool)
            or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be in the range (0, 1].")

        if not isinstance(do_sample, bool):
            raise TypeError("do_sample must be a boolean.")

        if not do_sample and num_return_sequences > 1:
            raise ValueError(
                "Multiple return sequences require do_sample=True."
            )

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "num_return_sequences": num_return_sequences,
                "pad_token_id": self.tokenizer.pad_token_id,
            }

            if do_sample:
                generation_kwargs.update({
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                })

            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    **generation_kwargs,
                )

            generated_texts = self.tokenizer.batch_decode(
                output_ids,
                skip_special_tokens=True,
            )

            if num_return_sequences == 1:
                return generated_texts[0]

            return generated_texts

        except Exception as exc:
            raise GenerationError(
                f"Text generation failed: {exc}"
            ) from exc

    def get_model_config(self) -> Dict[str, Any]:
        """Return important model configuration details."""
        if self.model is None:
            raise BaseModelError("Model has not been loaded.")

        config = self.model.config

        return {
            "model_name": self.model_name,
            "model_type": getattr(config, "model_type", None),
            "vocab_size": getattr(config, "vocab_size", None),
            "hidden_size": getattr(config, "hidden_size", None),
            "num_hidden_layers": getattr(
                config, "num_hidden_layers", None
            ),
            "num_attention_heads": getattr(
                config, "num_attention_heads", None
            ),
            "max_position_embeddings": getattr(
                config, "max_position_embeddings", None
            ),
            "device": str(self.device),
            "is_loaded": self.is_loaded,
        }

    def unload(self) -> None:
        """Release model and tokenizer references."""
        self.model = None
        self.tokenizer = None
        self.is_loaded = False

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

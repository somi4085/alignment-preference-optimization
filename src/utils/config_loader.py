
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


class ConfigError(Exception):
    """Base exception for configuration-related errors."""


class ConfigFileNotFoundError(ConfigError):
    """Raised when a configuration file does not exist."""


class ConfigLoadError(ConfigError):
    """Raised when a configuration file cannot be loaded."""


class ConfigValidationError(ConfigError):
    """Raised when configuration validation fails."""


class ConfigLoader:
    """
    Loads and manages YAML configuration files.

    Features:
    - YAML configuration loading
    - File existence validation
    - Invalid YAML handling
    - Required key validation
    - Nested configuration access
    - Default values
    """

    def __init__(self) -> None:
        self._config: Dict[str, Any] = {}
        self._config_path: Optional[Path] = None

    def load(
        self,
        file_path: Union[str, Path]
    ) -> Dict[str, Any]:
        """
        Load configuration from a YAML file.

        Args:
            file_path: Path to the YAML configuration file.

        Returns:
            Loaded configuration dictionary.

        Raises:
            ConfigFileNotFoundError: If file does not exist.
            ConfigLoadError: If YAML parsing or reading fails.
            ConfigValidationError: If root structure is invalid.
        """
        path = Path(file_path)

        if not path.exists():
            raise ConfigFileNotFoundError(
                f"Configuration file not found: {path}"
            )

        if not path.is_file():
            raise ConfigLoadError(
                f"Configuration path is not a file: {path}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                config = yaml.safe_load(file)

        except yaml.YAMLError as exc:
            raise ConfigLoadError(
                f"Invalid YAML syntax in {path}: {exc}"
            ) from exc

        except OSError as exc:
            raise ConfigLoadError(
                f"Unable to read configuration file {path}: {exc}"
            ) from exc

        if config is None:
            config = {}

        if not isinstance(config, dict):
            raise ConfigValidationError(
                "Configuration root must be a YAML mapping."
            )

        self._config = config
        self._config_path = path

        return self._config

    def get(
        self,
        key: str,
        default: Any = None
    ) -> Any:
        """
        Retrieve a top-level configuration value.
        """
        return self._config.get(key, default)

    def get_nested(
        self,
        key_path: str,
        default: Any = None
    ) -> Any:
        """
        Retrieve a nested configuration value.

        Example:
            get_nested("training.optimizer.learning_rate")
        """
        if not key_path:
            return default

        keys = key_path.split(".")
        current: Any = self._config

        for key in keys:
            if not isinstance(current, dict):
                return default

            if key not in current:
                return default

            current = current[key]

        return current

    def validate_required_keys(
        self,
        required_keys: list[str]
    ) -> None:
        """
        Validate that required top-level keys exist.
        """
        missing_keys = [
            key for key in required_keys
            if key not in self._config
        ]

        if missing_keys:
            raise ConfigValidationError(
                f"Missing required configuration keys: {missing_keys}"
            )

    def validate_nested_keys(
        self,
        required_keys: list[str]
    ) -> None:
        """
        Validate that required nested keys exist.

        Example:
            ["training.optimizer.learning_rate"]
        """
        missing_keys = []

        for key_path in required_keys:
            current: Any = self._config

            for key in key_path.split("."):
                if not isinstance(current, dict) or key not in current:
                    missing_keys.append(key_path)
                    break

                current = current[key]

        if missing_keys:
            raise ConfigValidationError(
                f"Missing required nested configuration keys: {missing_keys}"
            )

    def get_all(self) -> Dict[str, Any]:
        """
        Return the complete loaded configuration.
        """
        return self._config.copy()

    @property
    def config_path(self) -> Optional[Path]:
        """Return the path of the currently loaded configuration."""
        return self._config_path

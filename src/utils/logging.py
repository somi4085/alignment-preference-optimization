
import logging
import os
from pathlib import Path
from typing import Optional


class ProjectLogger:
    """
    Centralized logging system for Alignment and Preference
    Optimization project.

    Supports:
    - Console logging
    - File logging
    - Configurable log levels
    - Timestamped messages
    - Prevention of duplicate handlers
    """

    VALID_LEVELS = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    def __init__(
        self,
        name: str = "alignment_preference_optimization",
        log_dir: str = "logs",
        log_file: str = "training.log",
        level: str = "INFO",
        console: bool = True,
        file_logging: bool = True,
    ) -> None:

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Logger name must be a non-empty string.")

        if not isinstance(log_dir, str) or not log_dir.strip():
            raise ValueError("Log directory must be a non-empty string.")

        if not isinstance(log_file, str) or not log_file.strip():
            raise ValueError("Log filename must be a non-empty string.")

        if not isinstance(console, bool):
            raise TypeError("console must be a boolean.")

        if not isinstance(file_logging, bool):
            raise TypeError("file_logging must be a boolean.")

        if not console and not file_logging:
            raise ValueError(
                "At least one logging output must be enabled."
            )

        self.name = name
        self.log_dir = Path(log_dir)
        self.log_file = log_file
        self.level = self._validate_level(level)

        self.console = console
        self.file_logging = file_logging

        self.logger = logging.getLogger(self.name)

        self.logger.setLevel(self.level)
        self.logger.propagate = False

        self._configure_handlers()

    def _validate_level(self, level: str) -> int:
        """Validate and convert the logging level."""

        if not isinstance(level, str):
            raise TypeError("Logging level must be a string.")

        normalized_level = level.upper()

        if normalized_level not in self.VALID_LEVELS:
            raise ValueError(
                f"Invalid logging level: {level}. "
                f"Valid levels: {list(self.VALID_LEVELS)}"
            )

        return self.VALID_LEVELS[normalized_level]

    def _configure_handlers(self) -> None:
        """Configure console and file handlers."""

        formatter = logging.Formatter(
            fmt=(
                "%(asctime)s | %(levelname)s | "
                "%(name)s | %(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Remove previous handlers to avoid duplicate logs.
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()

        if self.console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(self.level)
            console_handler.setFormatter(formatter)

            self.logger.addHandler(console_handler)

        if self.file_logging:
            self.log_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            log_path = self.log_dir / self.log_file

            file_handler = logging.FileHandler(
                filename=log_path,
                encoding="utf-8",
            )

            file_handler.setLevel(self.level)
            file_handler.setFormatter(formatter)

            self.logger.addHandler(file_handler)

    def debug(self, message: str) -> None:
        self.logger.debug(message)

    def info(self, message: str) -> None:
        self.logger.info(message)

    def warning(self, message: str) -> None:
        self.logger.warning(message)

    def error(self, message: str) -> None:
        self.logger.error(message)

    def critical(self, message: str) -> None:
        self.logger.critical(message)

    def exception(self, message: str) -> None:
        """Log an error with exception traceback."""
        self.logger.exception(message)

    def set_level(self, level: str) -> None:
        """Change the logging level dynamically."""

        self.level = self._validate_level(level)
        self.logger.setLevel(self.level)

        for handler in self.logger.handlers:
            handler.setLevel(self.level)

    def get_logger(self) -> logging.Logger:
        """Return the underlying Python logger."""
        return self.logger

    def close(self) -> None:
        """Close and remove all configured handlers."""

        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()


def get_project_logger(
    name: str = "alignment_preference_optimization",
    log_dir: str = "logs",
    log_file: str = "training.log",
    level: str = "INFO",
) -> ProjectLogger:
    """
    Factory function for creating the project logger.
    """

    return ProjectLogger(
        name=name,
        log_dir=log_dir,
        log_file=log_file,
        level=level,
    )

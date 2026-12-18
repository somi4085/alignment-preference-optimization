import sys
import logging
import pytest
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.logging import (
    ProjectLogger,
    get_project_logger,
)


@pytest.fixture
def logger_instance(tmp_path):
    logger = ProjectLogger(
        name="test_project_logger",
        log_dir=str(tmp_path),
        log_file="test.log",
    )

    yield logger

    logger.close()


# --------------------------------------------------
# 1. Logger initialization
# --------------------------------------------------

def test_logger_default_initialization(tmp_path):
    logger = ProjectLogger(
        log_dir=str(tmp_path),
    )

    assert logger.name == "alignment_preference_optimization"
    assert logger.level == logging.INFO
    assert logger.console is True
    assert logger.file_logging is True

    logger.close()


def test_logger_custom_initialization(tmp_path):
    logger = ProjectLogger(
        name="custom_logger",
        log_dir=str(tmp_path),
        log_file="custom.log",
        level="DEBUG",
        console=False,
        file_logging=True,
    )

    assert logger.name == "custom_logger"
    assert logger.level == logging.DEBUG
    assert logger.console is False
    assert logger.file_logging is True

    logger.close()


def test_logger_returns_python_logger(logger_instance):
    logger = logger_instance.get_logger()

    assert isinstance(logger, logging.Logger)


def test_logger_propagation_disabled(logger_instance):
    assert logger_instance.logger.propagate is False


# --------------------------------------------------
# 2. Configuration validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_name",
    ["", "   ", None, 123],
)
def test_invalid_logger_name(tmp_path, invalid_name):
    with pytest.raises(ValueError):
        ProjectLogger(
            name=invalid_name,
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )


@pytest.mark.parametrize(
    "invalid_log_dir",
    ["", "   ", None, 123],
)
def test_invalid_log_directory(tmp_path, invalid_log_dir):
    with pytest.raises(ValueError):
        ProjectLogger(
            log_dir=invalid_log_dir,
            console=True,
            file_logging=False,
        )


@pytest.mark.parametrize(
    "invalid_log_file",
    ["", "   ", None, 123],
)
def test_invalid_log_filename(tmp_path, invalid_log_file):
    with pytest.raises(ValueError):
        ProjectLogger(
            log_dir=str(tmp_path),
            log_file=invalid_log_file,
            console=True,
            file_logging=False,
        )


@pytest.mark.parametrize(
    "invalid_level",
    ["INVALID", "", "TRACE", "   "],
)
def test_invalid_logging_level(tmp_path, invalid_level):
    with pytest.raises(ValueError):
        ProjectLogger(
            log_dir=str(tmp_path),
            level=invalid_level,
            console=True,
            file_logging=False,
        )


def test_non_string_logging_level(tmp_path):
    with pytest.raises(TypeError):
        ProjectLogger(
            log_dir=str(tmp_path),
            level=10,
            console=True,
            file_logging=False,
        )


def test_invalid_console_type(tmp_path):
    with pytest.raises(TypeError):
        ProjectLogger(
            log_dir=str(tmp_path),
            console=1,
            file_logging=False,
        )


def test_invalid_file_logging_type(tmp_path):
    with pytest.raises(TypeError):
        ProjectLogger(
            log_dir=str(tmp_path),
            console=True,
            file_logging="true",
        )


def test_at_least_one_output_required(tmp_path):
    with pytest.raises(ValueError):
        ProjectLogger(
            log_dir=str(tmp_path),
            console=False,
            file_logging=False,
        )


# --------------------------------------------------
# 3. Console logging
# --------------------------------------------------


def test_console_info_logging(tmp_path, capsys):
    logger = ProjectLogger(
        name="console_info_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
        level="INFO",
    )

    logger.info("Information message")

    captured = capsys.readouterr()

    assert "Information message" in captured.err
    assert "INFO" in captured.err

    logger.close()


def test_console_debug_logging(tmp_path, capsys):
    logger = ProjectLogger(
        name="console_debug_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
        level="DEBUG",
    )

    logger.debug("Debug message")

    captured = capsys.readouterr()

    assert "Debug message" in captured.err
    assert "DEBUG" in captured.err

    logger.close()


def test_console_warning_logging(tmp_path, capsys):
    logger = ProjectLogger(
        name="console_warning_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
    )

    logger.warning("Warning message")

    captured = capsys.readouterr()

    assert "Warning message" in captured.err
    assert "WARNING" in captured.err

    logger.close()


def test_console_error_logging(tmp_path, capsys):
    logger = ProjectLogger(
        name="console_error_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
    )

    logger.error("Error message")

    captured = capsys.readouterr()

    assert "Error message" in captured.err
    assert "ERROR" in captured.err

    logger.close()


def test_console_critical_logging(tmp_path, capsys):
    logger = ProjectLogger(
        name="console_critical_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
    )

    logger.critical("Critical message")

    captured = capsys.readouterr()

    assert "Critical message" in captured.err
    assert "CRITICAL" in captured.err

    logger.close()


# --------------------------------------------------
# 4. File logging
# --------------------------------------------------

def test_log_file_created(tmp_path):
    logger = ProjectLogger(
        name="file_creation_test",
        log_dir=str(tmp_path),
        log_file="training.log",
        console=False,
        file_logging=True,
    )

    log_path = tmp_path / "training.log"

    assert log_path.exists()

    logger.close()


def test_info_message_written_to_file(tmp_path):
    logger = ProjectLogger(
        name="file_info_test",
        log_dir=str(tmp_path),
        log_file="training.log",
        console=False,
        file_logging=True,
    )

    logger.info("Training started")
    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert "Training started" in content
    assert "INFO" in content


def test_multiple_messages_written_to_file(tmp_path):
    logger = ProjectLogger(
        name="multiple_messages_test",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
    )

    logger.info("Message one")
    logger.warning("Message two")
    logger.error("Message three")

    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert "Message one" in content
    assert "Message two" in content
    assert "Message three" in content


def test_nested_log_directory_creation(tmp_path):
    nested_dir = tmp_path / "nested" / "logs"

    logger = ProjectLogger(
        name="nested_directory_test",
        log_dir=str(nested_dir),
        console=False,
        file_logging=True,
    )

    assert nested_dir.exists()
    assert (nested_dir / "training.log").exists()

    logger.close()


def test_utf8_message_written_to_file(tmp_path):
    logger = ProjectLogger(
        name="utf8_test",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
    )

    logger.info("Training सफलतापूर्वक शुरू हुआ")
    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert "सफलतापूर्वक" in content


# --------------------------------------------------
# 5. Log level filtering
# --------------------------------------------------

@pytest.mark.parametrize(
    "level, visible, hidden",
    [
        ("DEBUG", "DEBUG message", None),
        ("INFO", "INFO message", "DEBUG message"),
        ("WARNING", "WARNING message", "INFO message"),
        ("ERROR", "ERROR message", "WARNING message"),
        ("CRITICAL", "CRITICAL message", "ERROR message"),
    ],
)
def test_log_level_filtering(
    tmp_path,
    level,
    visible,
    hidden,
):
    logger = ProjectLogger(
        name=f"filter_{level.lower()}",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
        level=level,
    )

    logger.debug("DEBUG message")
    logger.info("INFO message")
    logger.warning("WARNING message")
    logger.error("ERROR message")
    logger.critical("CRITICAL message")

    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert visible in content

    if hidden is not None:
        assert hidden not in content


# --------------------------------------------------
# 6. Dynamic log level
# --------------------------------------------------

def test_set_level_changes_logger_level(logger_instance):
    logger_instance.set_level("DEBUG")

    assert logger_instance.level == logging.DEBUG
    assert logger_instance.logger.level == logging.DEBUG


def test_set_level_updates_all_handlers(logger_instance):
    logger_instance.set_level("ERROR")

    for handler in logger_instance.logger.handlers:
        assert handler.level == logging.ERROR


def test_set_level_accepts_lowercase(logger_instance):
    logger_instance.set_level("warning")

    assert logger_instance.level == logging.WARNING


def test_set_level_rejects_invalid_level(logger_instance):
    with pytest.raises(ValueError):
        logger_instance.set_level("INVALID")


# --------------------------------------------------
# 7. Exception logging
# --------------------------------------------------

def test_exception_logging_includes_traceback(tmp_path):
    logger = ProjectLogger(
        name="exception_test",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
    )

    try:
        raise ValueError("Test exception")

    except ValueError:
        logger.exception("An exception occurred")

    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert "An exception occurred" in content
    assert "ValueError" in content
    assert "Test exception" in content
    assert "Traceback" in content


# --------------------------------------------------
# 8. Handler management
# --------------------------------------------------

def test_console_handler_created(tmp_path):
    logger = ProjectLogger(
        name="console_handler_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
    )

    assert len(logger.logger.handlers) == 1
    assert isinstance(
        logger.logger.handlers[0],
        logging.StreamHandler,
    )

    logger.close()


def test_file_handler_created(tmp_path):
    logger = ProjectLogger(
        name="file_handler_test",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
    )

    assert len(logger.logger.handlers) == 1
    assert isinstance(
        logger.logger.handlers[0],
        logging.FileHandler,
    )

    logger.close()


def test_both_handlers_created(tmp_path):
    logger = ProjectLogger(
        name="both_handlers_test",
        log_dir=str(tmp_path),
        console=True,
        file_logging=True,
    )

    assert len(logger.logger.handlers) == 2

    logger.close()


def test_reinitialization_does_not_duplicate_handlers(tmp_path):
    name = "duplicate_handler_test"

    first = ProjectLogger(
        name=name,
        log_dir=str(tmp_path),
        console=True,
        file_logging=True,
    )

    assert len(first.logger.handlers) == 2

    second = ProjectLogger(
        name=name,
        log_dir=str(tmp_path),
        console=True,
        file_logging=True,
    )

    assert len(second.logger.handlers) == 2

    second.close()


def test_close_removes_all_handlers(logger_instance):
    logger_instance.close()

    assert len(logger_instance.logger.handlers) == 0


# --------------------------------------------------
# 9. Factory function
# --------------------------------------------------

def test_get_project_logger_returns_project_logger(tmp_path):
    logger = get_project_logger(
        name="factory_test",
        log_dir=str(tmp_path),
    )

    assert isinstance(logger, ProjectLogger)

    logger.close()


def test_factory_function_creates_log_file(tmp_path):
    logger = get_project_logger(
        name="factory_file_test",
        log_dir=str(tmp_path),
    )

    assert (tmp_path / "training.log").exists()

    logger.close()


# --------------------------------------------------
# 10. Formatter validation
# --------------------------------------------------

def test_log_format_contains_expected_fields(tmp_path):
    logger = ProjectLogger(
        name="formatter_test",
        log_dir=str(tmp_path),
        console=False,
        file_logging=True,
    )

    logger.info("Formatter validation")
    logger.close()

    content = (tmp_path / "training.log").read_text(
        encoding="utf-8"
    )

    assert "INFO" in content
    assert "formatter_test" in content
    assert "Formatter validation" in content
    assert "|" in content

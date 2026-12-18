
import logging
import uuid
from io import StringIO

import pytest

from src.utils.logging import ProjectLogger, get_project_logger


@pytest.fixture
def logger_name():
    return f"test_logger_{uuid.uuid4().hex}"


@pytest.fixture
def project_logger(logger_name, tmp_path):
    logger = ProjectLogger(
        name=logger_name,
        log_dir=str(tmp_path),
        console=True,
        file_logging=False,
    )
    yield logger
    logger.close()


def capture_console_output(logger):
    stream = StringIO()

    for handler in logger.logger.handlers:
        if type(handler) is logging.StreamHandler:
            handler.setStream(stream)

    return stream


# =========================================================
# 1. INITIALIZATION TESTS
# =========================================================

class TestProjectLoggerInitialization:

    def test_default_initialization(self, tmp_path):
        logger = ProjectLogger(
            name=f"default_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
        )

        assert logger.level == logging.INFO
        assert logger.console is True
        assert logger.file_logging is True

        logger.close()

    def test_custom_name(self, tmp_path):
        logger = ProjectLogger(
            name="custom_logger",
            log_dir=str(tmp_path),
            console=False,
            file_logging=True,
        )

        assert logger.name == "custom_logger"
        logger.close()

    def test_custom_level(self, tmp_path):
        logger = ProjectLogger(
            name=f"debug_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            level="DEBUG",
            console=False,
            file_logging=True,
        )

        assert logger.level == logging.DEBUG
        logger.close()

    def test_level_is_case_insensitive(self, tmp_path):
        logger = ProjectLogger(
            name=f"lower_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            level="debug",
            console=False,
            file_logging=True,
        )

        assert logger.level == logging.DEBUG
        logger.close()

    def test_console_disabled(self, tmp_path):
        logger = ProjectLogger(
            name=f"no_console_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=False,
            file_logging=True,
        )

        console_handlers = [
            handler
            for handler in logger.logger.handlers
            if type(handler) is logging.StreamHandler
        ]

        assert len(console_handlers) == 0
        logger.close()

    def test_file_logging_disabled(self, tmp_path):
        logger = ProjectLogger(
            name=f"no_file_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        file_handlers = [
            handler
            for handler in logger.logger.handlers
            if isinstance(handler, logging.FileHandler)
        ]

        assert len(file_handlers) == 0
        logger.close()

    def test_both_outputs_disabled_raises_error(self, tmp_path):
        with pytest.raises(ValueError):
            ProjectLogger(
                name=f"invalid_{uuid.uuid4().hex}",
                log_dir=str(tmp_path),
                console=False,
                file_logging=False,
            )


# =========================================================
# 2. INPUT VALIDATION TESTS
# =========================================================

class TestInputValidation:

    @pytest.mark.parametrize(
        "name",
        ["", None, 123, False],
    )
    def test_invalid_name(self, name, tmp_path):
        with pytest.raises((ValueError, TypeError)):
            ProjectLogger(
                name=name,
                log_dir=str(tmp_path),
            )

    @pytest.mark.parametrize(
        "level",
        ["INVALID", "", None, 123, False],
    )
    def test_invalid_level(self, level, tmp_path):
        with pytest.raises((ValueError, TypeError)):
            ProjectLogger(
                name=f"invalid_{uuid.uuid4().hex}",
                log_dir=str(tmp_path),
                level=level,
            )

    @pytest.mark.parametrize(
        "console,file_logging",
        [
            (1, True),
            (True, 0),
            ("yes", True),
            (True, None),
        ],
    )
    def test_invalid_output_flags(
        self, console, file_logging, tmp_path
    ):
        with pytest.raises((ValueError, TypeError)):
            ProjectLogger(
                name=f"flags_{uuid.uuid4().hex}",
                log_dir=str(tmp_path),
                console=console,
                file_logging=file_logging,
            )


# =========================================================
# 3. CONSOLE LOGGING TESTS
# =========================================================

class TestConsoleLogging:

    def test_info_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info("Information message")

        assert "Information message" in stream.getvalue()

    def test_warning_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.warning("Warning message")

        assert "Warning message" in stream.getvalue()

    def test_error_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.error("Error message")

        assert "Error message" in stream.getvalue()

    def test_critical_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.critical("Critical message")

        assert "Critical message" in stream.getvalue()

    def test_debug_message(self, project_logger):
        project_logger.set_level("DEBUG")
        stream = capture_console_output(project_logger)

        project_logger.debug("Debug message")

        assert "Debug message" in stream.getvalue()

    def test_console_output_contains_logger_name(
        self, project_logger
    ):
        stream = capture_console_output(project_logger)

        project_logger.info("Logger name test")

        assert project_logger.name in stream.getvalue()

    def test_console_output_contains_timestamp(
        self, project_logger
    ):
        stream = capture_console_output(project_logger)

        project_logger.info("Timestamp test")

        output = stream.getvalue()

        assert "|" in output
        assert "INFO" in output


# =========================================================
# 4. FILE LOGGING TESTS
# =========================================================

class TestFileLogging:

    def test_log_file_created(self, tmp_path):
        logger = ProjectLogger(
            name=f"file_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=False,
            file_logging=True,
        )

        assert (tmp_path / "training.log").exists()
        logger.close()

    def test_info_message_written_to_file(self, tmp_path):
        logger = ProjectLogger(
            name=f"file_info_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=False,
            file_logging=True,
        )

        logger.info("File information message")
        logger.close()

        content = (tmp_path / "training.log").read_text(
            encoding="utf-8"
        )

        assert "File information message" in content

    def test_warning_message_written_to_file(self, tmp_path):
        logger = ProjectLogger(
            name=f"file_warning_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=False,
            file_logging=True,
        )

        logger.warning("File warning message")
        logger.close()

        content = (tmp_path / "training.log").read_text(
            encoding="utf-8"
        )

        assert "File warning message" in content

    def test_custom_log_filename(self, tmp_path):
        logger = ProjectLogger(
            name=f"custom_file_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            log_file="custom.log",
            console=False,
            file_logging=True,
        )

        assert (tmp_path / "custom.log").exists()
        logger.close()

    def test_nested_log_directory_created(self, tmp_path):
        nested_dir = tmp_path / "nested" / "logs"

        logger = ProjectLogger(
            name=f"nested_{uuid.uuid4().hex}",
            log_dir=str(nested_dir),
            console=False,
            file_logging=True,
        )

        assert nested_dir.exists()
        logger.close()


# =========================================================
# 5. LOG LEVEL TESTS
# =========================================================

class TestLogLevels:

    @pytest.mark.parametrize(
        "level,expected",
        [
            ("DEBUG", logging.DEBUG),
            ("INFO", logging.INFO),
            ("WARNING", logging.WARNING),
            ("ERROR", logging.ERROR),
            ("CRITICAL", logging.CRITICAL),
        ],
    )
    def test_valid_log_levels(
        self, level, expected, tmp_path
    ):
        logger = ProjectLogger(
            name=f"level_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            level=level,
            console=False,
            file_logging=True,
        )

        assert logger.level == expected
        logger.close()

    def test_set_level_changes_logger_level(self, project_logger):
        project_logger.set_level("DEBUG")

        assert project_logger.logger.level == logging.DEBUG

    def test_set_level_changes_handler_level(self, project_logger):
        project_logger.set_level("ERROR")

        for handler in project_logger.logger.handlers:
            assert handler.level == logging.ERROR

    def test_set_level_changes_console_behavior(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.set_level("ERROR")

        project_logger.info("Should not appear")
        project_logger.error("Should appear")

        output = stream.getvalue()

        assert "Should not appear" not in output
        assert "Should appear" in output

    def test_set_invalid_level_raises_error(self, project_logger):
        with pytest.raises((ValueError, TypeError)):
            project_logger.set_level("INVALID")


# =========================================================
# 6. HANDLER MANAGEMENT TESTS
# =========================================================

class TestHandlerManagement:

    def test_console_handler_added(self, project_logger):
        console_handlers = [
            handler
            for handler in project_logger.logger.handlers
            if type(handler) is logging.StreamHandler
        ]

        assert len(console_handlers) == 1

    def test_only_console_handler_added(self, project_logger):
        console_handlers = [
            handler
            for handler in project_logger.logger.handlers
            if type(handler) is logging.StreamHandler
        ]

        file_handlers = [
            handler
            for handler in project_logger.logger.handlers
            if isinstance(handler, logging.FileHandler)
        ]

        assert len(console_handlers) == 1
        assert len(file_handlers) == 0

    def test_propagation_disabled(self, project_logger):
        assert project_logger.logger.propagate is False

    def test_get_logger_returns_standard_logger(self, project_logger):
        logger = project_logger.get_logger()

        assert isinstance(logger, logging.Logger)

    def test_close_removes_handlers(self, tmp_path):
        logger = ProjectLogger(
            name=f"close_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        assert len(logger.logger.handlers) > 0

        logger.close()

        assert len(logger.logger.handlers) == 0

    def test_multiple_instances_do_not_duplicate_handlers(
        self, tmp_path
    ):
        name = f"duplicate_{uuid.uuid4().hex}"

        first = ProjectLogger(
            name=name,
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        second = ProjectLogger(
            name=name,
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        console_handlers = [
            handler
            for handler in second.logger.handlers
            if type(handler) is logging.StreamHandler
        ]

        assert len(console_handlers) == 1

        second.close()


# =========================================================
# 7. EXCEPTION LOGGING TESTS
# =========================================================

class TestExceptionLogging:

    def test_exception_message_logged(self, project_logger):
        stream = capture_console_output(project_logger)

        try:
            raise ValueError("Test exception")
        except ValueError:
            project_logger.exception("Exception occurred")

        output = stream.getvalue()

        assert "Exception occurred" in output
        assert "Test exception" in output

    def test_exception_traceback_logged(self, project_logger):
        stream = capture_console_output(project_logger)

        try:
            raise RuntimeError("Traceback test")
        except RuntimeError:
            project_logger.exception("Runtime error")

        output = stream.getvalue()

        assert "Runtime error" in output
        assert "Traceback" in output
        assert "RuntimeError" in output


# =========================================================
# 8. MESSAGE HANDLING TESTS
# =========================================================

class TestMessageHandling:

    def test_unicode_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info("नमस्ते दुनिया")

        assert "नमस्ते दुनिया" in stream.getvalue()

    def test_numeric_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info(12345)

        assert "12345" in stream.getvalue()

    def test_formatted_string_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info("Training epoch: {}".format(10))

        assert "Training epoch: 10" in stream.getvalue()

    def test_multiline_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info("Line 1\nLine 2")

        output = stream.getvalue()

        assert "Line 1" in output
        assert "Line 2" in output

    def test_empty_string_message(self, project_logger):
        stream = capture_console_output(project_logger)

        project_logger.info("")

        assert "INFO" in stream.getvalue()


# =========================================================
# 9. FACTORY FUNCTION TESTS
# =========================================================

class TestFactoryFunction:

    def test_factory_returns_project_logger(self, tmp_path):
        logger = get_project_logger(
            name=f"factory_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
        )

        assert isinstance(logger, ProjectLogger)
        logger.close()

    def test_factory_respects_custom_level(self, tmp_path):
        logger = get_project_logger(
            name=f"factory_level_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            level="DEBUG",
        )

        assert logger.level == logging.DEBUG
        logger.close()


# =========================================================
# 10. CLEANUP TESTS
# =========================================================

class TestCleanup:

    def test_close_can_be_called(self, tmp_path):
        logger = ProjectLogger(
            name=f"cleanup_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        logger.close()

    def test_close_multiple_times(self, tmp_path):
        logger = ProjectLogger(
            name=f"cleanup_multiple_{uuid.uuid4().hex}",
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        logger.close()
        logger.close()

    def test_logger_can_be_reinitialized_after_close(self, tmp_path):
        name = f"reinitialize_{uuid.uuid4().hex}"

        first = ProjectLogger(
            name=name,
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        first.close()

        second = ProjectLogger(
            name=name,
            log_dir=str(tmp_path),
            console=True,
            file_logging=False,
        )

        assert len(second.logger.handlers) == 1
        second.close()

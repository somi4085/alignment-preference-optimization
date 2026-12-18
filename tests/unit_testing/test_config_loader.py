
import pytest

from src.utils.config_loader import (
    ConfigLoader,
    ConfigFileNotFoundError,
    ConfigLoadError,
    ConfigValidationError,
)


# 1. Valid YAML Loading
def test_load_valid_yaml(tmp_path):
    config_file = tmp_path / "test_config.yaml"

    config_content = """
model:
  name: gpt2
  max_length: 512

training:
  learning_rate: 0.0001
  batch_size: 8
"""

    config_file.write_text(config_content, encoding="utf-8")

    expected_config = {
        "model": {
            "name": "gpt2",
            "max_length": 512
        },
        "training": {
            "learning_rate": 0.0001,
            "batch_size": 8
        }
    }

    loader = ConfigLoader()
    actual_config = loader.load(config_file)

    assert actual_config == expected_config
    assert loader.get_all() == expected_config
    assert loader.config_path == config_file


# 2. Missing Configuration File
def test_load_missing_file(tmp_path):
    config_file = tmp_path / "missing.yaml"

    loader = ConfigLoader()

    with pytest.raises(ConfigFileNotFoundError):
        loader.load(config_file)


# 3. Invalid YAML Syntax
def test_load_invalid_yaml(tmp_path):
    config_file = tmp_path / "invalid.yaml"

    config_file.write_text(
        "model:\n  name: [gpt2\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()

    with pytest.raises(ConfigLoadError):
        loader.load(config_file)


# 4. Empty YAML File
def test_load_empty_yaml(tmp_path):
    config_file = tmp_path / "empty.yaml"
    config_file.write_text("", encoding="utf-8")

    loader = ConfigLoader()
    config = loader.load(config_file)

    assert config == {}
    assert loader.get_all() == {}


# 5. Invalid Root Structure
def test_load_yaml_list_as_root(tmp_path):
    config_file = tmp_path / "list.yaml"

    config_file.write_text(
        "- item1\n- item2\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()

    with pytest.raises(ConfigValidationError):
        loader.load(config_file)


# 6. Get Top-Level Configuration
def test_get_top_level_value(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "model: gpt2\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get("model") == "gpt2"


# 7. Get Missing Top-Level Key
def test_get_missing_key_with_default(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: gpt2\n", encoding="utf-8")

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get("batch_size", 8) == 8
    assert loader.get("missing") is None


# 8. Get Nested Configuration
def test_get_nested_value(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        """
training:
  optimizer:
    learning_rate: 0.0001
    weight_decay: 0.01
""",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get_nested(
        "training.optimizer.learning_rate"
    ) == 0.0001

    assert loader.get_nested(
        "training.optimizer.weight_decay"
    ) == 0.01


# 9. Get Missing Nested Key
def test_get_missing_nested_value(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "training:\n  batch_size: 8\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get_nested(
        "training.learning_rate",
        default=0.001
    ) == 0.001


# 10. Validate Required Top-Level Keys
def test_validate_required_keys_success(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "model: gpt2\ntraining: enabled\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    loader.validate_required_keys(["model", "training"])


# 11. Missing Required Top-Level Keys
def test_validate_required_keys_failure(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: gpt2\n", encoding="utf-8")

    loader = ConfigLoader()
    loader.load(config_file)

    with pytest.raises(ConfigValidationError):
        loader.validate_required_keys(["model", "training"])


# 12. Validate Required Nested Keys
def test_validate_nested_keys_success(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        """
training:
  optimizer:
    learning_rate: 0.0001
""",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    loader.validate_nested_keys([
        "training.optimizer.learning_rate"
    ])


# 13. Missing Required Nested Keys
def test_validate_nested_keys_failure(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        """
training:
  optimizer:
    learning_rate: 0.0001
""",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    with pytest.raises(ConfigValidationError):
        loader.validate_nested_keys([
            "training.optimizer.missing_key"
        ])


# 14. Empty Nested Key Path
def test_get_nested_empty_key_path(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: gpt2\n", encoding="utf-8")

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get_nested("") is None
    assert loader.get_nested("", default="fallback") == "fallback"


# 15. Nested Key Through Non-Dictionary Value
def test_get_nested_through_non_dictionary(tmp_path):
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        "training: enabled\n",
        encoding="utf-8"
    )

    loader = ConfigLoader()
    loader.load(config_file)

    assert loader.get_nested(
        "training.optimizer.learning_rate",
        default=0.001
    ) == 0.001


# 16. Configuration Copy
def test_get_all_returns_copy(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: gpt2\n", encoding="utf-8")

    loader = ConfigLoader()
    loader.load(config_file)

    config_copy = loader.get_all()
    config_copy["model"] = "modified"

    assert loader.get("model") == "gpt2"


# 17. Configuration Path
def test_config_path(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: gpt2\n", encoding="utf-8")

    loader = ConfigLoader()

    assert loader.config_path is None

    loader.load(config_file)

    assert loader.config_path == config_file


# 18. Directory Instead of File
def test_load_directory_instead_of_file(tmp_path):
    loader = ConfigLoader()

    with pytest.raises(ConfigLoadError):
        loader.load(tmp_path)

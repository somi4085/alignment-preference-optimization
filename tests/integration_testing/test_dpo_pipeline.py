
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from types import SimpleNamespace

from src.dpo.dpo_loss import DPOLoss
from src.dpo.dpo_trainer import DPOTrainer


# ============================================================
# Fake Tokenizer
# ============================================================

class FakeTokenizer:

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.padding_side = "right"
        self.vocab_size = 32

    def encode_text(self, text, max_length=None):
        ids = [
            (ord(character) % (self.vocab_size - 3)) + 3
            for character in text
        ]

        if max_length is not None:
            ids = ids[:max_length]

        return ids or [3]

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=None,
        return_tensors="pt",
        add_special_tokens=True,
    ):

        if isinstance(texts, str):
            texts = [texts]

        encoded = [
            self.encode_text(
                text,
                max_length=max_length if truncation else None,
            )
            for text in texts
        ]

        if not padding:
            return {"input_ids": encoded}

        max_size = max(len(ids) for ids in encoded)

        input_ids = []
        attention_masks = []

        for ids in encoded:
            padding_length = max_size - len(ids)

            if self.padding_side == "right":
                padded = ids + [self.pad_token_id] * padding_length
                mask = [1] * len(ids) + [0] * padding_length
            else:
                padded = [self.pad_token_id] * padding_length + ids
                mask = [0] * padding_length + [1] * len(ids)

            input_ids.append(padded)
            attention_masks.append(mask)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
        }


# ============================================================
# Fake Causal Language Model
# ============================================================

class FakeCausalLM(nn.Module):

    def __init__(self, vocab_size=32, hidden_size=8):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
    ):

        hidden_states = self.embedding(input_ids)

        logits = self.lm_head(hidden_states)

        return SimpleNamespace(
            logits=logits,
        )


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def policy_model():
    torch.manual_seed(42)
    return FakeCausalLM()


@pytest.fixture
def reference_model():
    torch.manual_seed(123)
    return FakeCausalLM()


@pytest.fixture
def records():
    return [
        {
            "prompt": "Explain AI: ",
            "chosen": "Artificial intelligence is useful.",
            "rejected": "I do not know.",
        },
        {
            "prompt": "Explain ML: ",
            "chosen": "Machine learning studies data.",
            "rejected": "Nothing to explain.",
        },
    ]


@pytest.fixture
def trainer(
    policy_model,
    reference_model,
    tokenizer,
):

    return DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        beta=0.1,
        learning_rate=1e-3,
        max_length=128,
        label_smoothing=0.0,
        loss_type="sigmoid",
        max_grad_norm=1.0,
        gradient_accumulation_steps=1,
    )


# ============================================================
# 1. DPO Loss Initialization
# ============================================================

def test_dpo_loss_initialization():

    loss = DPOLoss(
        beta=0.1,
        label_smoothing=0.1,
        loss_type="sigmoid",
    )

    assert loss.beta == pytest.approx(0.1)
    assert loss.label_smoothing == pytest.approx(0.1)
    assert loss.loss_type == "sigmoid"


def test_dpo_loss_rejects_invalid_beta():

    with pytest.raises(ValueError):
        DPOLoss(beta=0)


def test_dpo_loss_rejects_negative_beta():

    with pytest.raises(ValueError):
        DPOLoss(beta=-0.1)


def test_dpo_loss_rejects_invalid_label_smoothing():

    with pytest.raises(ValueError):
        DPOLoss(label_smoothing=-0.1)

    with pytest.raises(ValueError):
        DPOLoss(label_smoothing=0.5)


def test_dpo_loss_rejects_unsupported_loss_type():

    with pytest.raises(ValueError):
        DPOLoss(loss_type="unsupported")


# ============================================================
# 2. DPO Loss Input Validation
# ============================================================

def test_dpo_loss_rejects_non_tensor_inputs():

    loss = DPOLoss()

    with pytest.raises(TypeError):
        loss.compute_log_ratios(
            [1.0],
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )


def test_dpo_loss_rejects_wrong_dimensions():

    loss = DPOLoss()

    with pytest.raises(ValueError):
        loss.compute_log_ratios(
            torch.tensor([[1.0, 2.0]]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )


def test_dpo_loss_rejects_mismatched_shapes():

    loss = DPOLoss()

    with pytest.raises(ValueError):
        loss.compute_log_ratios(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0]),
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0, 2.0]),
        )


def test_dpo_loss_rejects_non_finite_inputs():

    loss = DPOLoss()

    with pytest.raises(ValueError):
        loss.compute_log_ratios(
            torch.tensor([float("nan")]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )


# ============================================================
# 3. DPO Log Ratio Calculation
# ============================================================

def test_compute_log_ratios_returns_expected_values():

    loss = DPOLoss(beta=0.1)

    result = loss.compute_log_ratios(
        policy_chosen_logps=torch.tensor([-2.0, -3.0]),
        policy_rejected_logps=torch.tensor([-4.0, -5.0]),
        reference_chosen_logps=torch.tensor([-3.0, -4.0]),
        reference_rejected_logps=torch.tensor([-5.0, -6.0]),
    )

    assert result["chosen_log_ratio"].tolist() == pytest.approx(
        [1.0, 1.0]
    )

    assert result["rejected_log_ratio"].tolist() == pytest.approx(
        [1.0, 1.0]
    )

    assert result["logits"].tolist() == pytest.approx(
        [0.0, 0.0]
    )


def test_compute_log_ratios_produces_positive_logits():

    loss = DPOLoss(beta=0.1)

    result = loss.compute_log_ratios(
        torch.tensor([-1.0]),
        torch.tensor([-5.0]),
        torch.tensor([-3.0]),
        torch.tensor([-4.0]),
    )

    assert result["logits"].item() > 0


# ============================================================
# 4. Sigmoid DPO Loss
# ============================================================

def test_sigmoid_dpo_loss_returns_required_metrics():

    loss = DPOLoss(
        beta=0.1,
        loss_type="sigmoid",
    )

    result = loss(
        torch.tensor([-1.0, -2.0]),
        torch.tensor([-4.0, -5.0]),
        torch.tensor([-2.0, -3.0]),
        torch.tensor([-4.0, -6.0]),
    )

    required_keys = {
        "loss",
        "losses",
        "logits",
        "chosen_rewards",
        "rejected_rewards",
        "reward_margin",
        "preference_accuracy",
    }

    assert required_keys.issubset(result.keys())


def test_sigmoid_dpo_loss_is_finite():

    loss = DPOLoss()

    result = loss(
        torch.tensor([-1.0, -2.0]),
        torch.tensor([-4.0, -5.0]),
        torch.tensor([-2.0, -3.0]),
        torch.tensor([-4.0, -6.0]),
    )

    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["losses"]).all()


def test_sigmoid_dpo_loss_supports_backward():

    loss = DPOLoss()

    policy_chosen = torch.tensor(
        [-1.0, -2.0],
        requires_grad=True,
    )

    policy_rejected = torch.tensor(
        [-4.0, -5.0],
        requires_grad=True,
    )

    result = loss(
        policy_chosen,
        policy_rejected,
        torch.tensor([-2.0, -3.0]),
        torch.tensor([-4.0, -6.0]),
    )

    result["loss"].backward()

    assert policy_chosen.grad is not None
    assert policy_rejected.grad is not None


def test_sigmoid_dpo_loss_label_smoothing():

    loss = DPOLoss(
        beta=0.1,
        label_smoothing=0.1,
    )

    result = loss(
        torch.tensor([-1.0]),
        torch.tensor([-4.0]),
        torch.tensor([-2.0]),
        torch.tensor([-5.0]),
    )

    assert result["loss"].item() > 0


# ============================================================
# 5. IPO Loss
# ============================================================

def test_ipo_loss_initialization():

    loss = DPOLoss(
        beta=0.2,
        loss_type="ipo",
    )

    assert loss.loss_type == "ipo"


def test_ipo_loss_returns_finite_result():

    loss = DPOLoss(
        beta=0.1,
        loss_type="ipo",
    )

    result = loss(
        torch.tensor([-1.0, -2.0]),
        torch.tensor([-4.0, -5.0]),
        torch.tensor([-2.0, -3.0]),
        torch.tensor([-4.0, -6.0]),
    )

    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["losses"]).all()


def test_ipo_loss_supports_backward():

    loss = DPOLoss(
        beta=0.1,
        loss_type="ipo",
    )

    policy_chosen = torch.tensor(
        [-1.0, -2.0],
        requires_grad=True,
    )

    result = loss(
        policy_chosen,
        torch.tensor([-4.0, -5.0]),
        torch.tensor([-2.0, -3.0]),
        torch.tensor([-4.0, -6.0]),
    )

    result["loss"].backward()

    assert policy_chosen.grad is not None


# ============================================================
# 6. DPO Reward Metrics
# ============================================================

def test_dpo_reward_metrics_are_detached():

    loss = DPOLoss()

    result = loss(
        torch.tensor([-1.0], requires_grad=True),
        torch.tensor([-4.0], requires_grad=True),
        torch.tensor([-2.0]),
        torch.tensor([-5.0]),
    )

    assert result["chosen_rewards"].requires_grad is False
    assert result["rejected_rewards"].requires_grad is False
    assert result["reward_margin"].requires_grad is False
    assert result["preference_accuracy"].requires_grad is False


def test_dpo_preference_accuracy():

    loss = DPOLoss()

    result = loss(
        policy_chosen_logps=torch.tensor([-1.0, -5.0]),
        policy_rejected_logps=torch.tensor([-4.0, -2.0]),
        reference_chosen_logps=torch.tensor([-2.0, -2.0]),
        reference_rejected_logps=torch.tensor([-3.0, -3.0]),
    )

    assert result["preference_accuracy"].item() == pytest.approx(
        0.5
    )


# ============================================================
# 7. DPO Trainer Initialization
# ============================================================

def test_dpo_trainer_initialization(trainer):

    assert trainer.policy_model is not None
    assert trainer.reference_model is not None
    assert trainer.tokenizer is not None
    assert trainer.optimizer is not None
    assert isinstance(trainer.dpo_loss, DPOLoss)


def test_dpo_trainer_freezes_reference_model(trainer):

    assert trainer.reference_model.training is False

    for parameter in trainer.reference_model.parameters():
        assert parameter.requires_grad is False


def test_dpo_trainer_keeps_policy_trainable(trainer):

    assert any(
        parameter.requires_grad
        for parameter in trainer.policy_model.parameters()
    )


def test_dpo_trainer_initializes_empty_history(trainer):

    assert trainer.training_history == []
    assert trainer.optimizer_steps == 0


def test_dpo_trainer_rejects_invalid_learning_rate(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            learning_rate=0,
        )


def test_dpo_trainer_rejects_invalid_max_length(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            max_length=0,
        )


def test_dpo_trainer_rejects_invalid_gradient_accumulation(
    policy_model,
    reference_model,
    tokenizer,
):

    with pytest.raises(ValueError):

        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
            gradient_accumulation_steps=0,
        )


def test_dpo_trainer_rejects_missing_pad_token(
    policy_model,
    reference_model,
    tokenizer,
):

    tokenizer.pad_token_id = None

    with pytest.raises(ValueError):

        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
        )


def test_dpo_trainer_rejects_frozen_policy(
    reference_model,
    tokenizer,
):

    policy_model = FakeCausalLM()

    for parameter in policy_model.parameters():
        parameter.requires_grad = False

    with pytest.raises(ValueError):

        DPOTrainer(
            policy_model,
            reference_model,
            tokenizer,
        )


# ============================================================
# 8. Record Validation
# ============================================================

def test_validate_records_accepts_valid_records(
    trainer,
    records,
):

    trainer._validate_records(records)


def test_validate_records_rejects_empty_records(trainer):

    with pytest.raises(ValueError):
        trainer._validate_records([])


def test_validate_records_rejects_non_dictionary(trainer):

    with pytest.raises(TypeError):
        trainer._validate_records(["invalid"])


def test_validate_records_rejects_missing_field(trainer):

    invalid_record = {
        "prompt": "Explain AI",
        "chosen": "Good answer",
    }

    with pytest.raises(ValueError):
        trainer._validate_records([invalid_record])


def test_validate_records_rejects_non_string_field(trainer):

    invalid_record = {
        "prompt": "Explain AI",
        "chosen": 123,
        "rejected": "Bad answer",
    }

    with pytest.raises(TypeError):
        trainer._validate_records([invalid_record])


def test_validate_records_rejects_empty_field(trainer):

    invalid_record = {
        "prompt": "Explain AI",
        "chosen": "   ",
        "rejected": "Bad answer",
    }

    with pytest.raises(ValueError):
        trainer._validate_records([invalid_record])


def test_validate_records_rejects_identical_responses(trainer):

    invalid_record = {
        "prompt": "Explain AI",
        "chosen": "Same answer",
        "rejected": " Same answer ",
    }

    with pytest.raises(ValueError):
        trainer._validate_records([invalid_record])


# ============================================================
# 9. Tokenization
# ============================================================

def test_tokenize_pair_returns_required_fields(
    trainer,
):

    result = trainer._tokenize_pair(
        prompts=["Explain AI: "],
        responses=["Artificial intelligence."],
    )

    assert {
        "input_ids",
        "attention_mask",
        "labels",
    }.issubset(result.keys())


def test_tokenize_pair_returns_correct_shapes(trainer):

    result = trainer._tokenize_pair(
        prompts=[
            "Explain AI: ",
            "Explain ML: ",
        ],
        responses=[
            "Artificial intelligence.",
            "Machine learning.",
        ],
    )

    assert result["input_ids"].shape[0] == 2
    assert result["attention_mask"].shape == result["input_ids"].shape
    assert result["labels"].shape == result["input_ids"].shape


def test_tokenize_pair_masks_prompt_tokens(trainer):

    prompt = "Explain AI: "
    response = "Good answer."

    result = trainer._tokenize_pair(
        prompts=[prompt],
        responses=[response],
    )

    prompt_length = len(
        tokenizer_ids := trainer.tokenizer.encode_text(prompt)
    )

    assert torch.all(
        result["labels"][0, :prompt_length] == -100
    )

    assert torch.all(
        result["labels"][0, prompt_length:] != -100
    )

    assert len(tokenizer_ids) > 0


def test_tokenize_pair_restores_padding_side(trainer):

    trainer.tokenizer.padding_side = "left"

    trainer._tokenize_pair(
        ["Explain AI"],
        ["Good answer"],
    )

    assert trainer.tokenizer.padding_side == "left"



def test_tokenize_pair_rejects_zero_response_tokens(
    policy_model,
    reference_model,
    tokenizer,
):
    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        max_length=5,
    )

    # Prompt consumes the complete token budget.
    # No response tokens can remain after truncation.
    with pytest.raises(ValueError):
        trainer._tokenize_pair(
            ["ABCDE"],
            ["response"],
        )

# ============================================================
# 10. Sequence Log Probabilities
# ============================================================

def test_get_sequence_logps_returns_batch_shape(
    trainer,
    records,
):

    batch = trainer._tokenize_pair(
        [record["prompt"] for record in records],
        [record["chosen"] for record in records],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    assert result.shape == (2,)
    assert torch.isfinite(result).all()


def test_get_sequence_logps_supports_backward(
    trainer,
    records,
):

    batch = trainer._tokenize_pair(
        [record["prompt"] for record in records],
        [record["chosen"] for record in records],
    )

    result = trainer._get_sequence_logps(
        trainer.policy_model,
        batch,
    )

    result.sum().backward()

    assert any(
        parameter.grad is not None
        for parameter in trainer.policy_model.parameters()
    )


# ============================================================
# 11. Chosen and Rejected Batch Log Probabilities
# ============================================================

def test_compute_batch_logps_returns_required_fields(
    trainer,
    records,
):

    result = trainer.compute_batch_logps(records)

    required_keys = {
        "policy_chosen_logps",
        "policy_rejected_logps",
        "reference_chosen_logps",
        "reference_rejected_logps",
    }

    assert required_keys.issubset(result.keys())


def test_compute_batch_logps_returns_correct_shapes(
    trainer,
    records,
):

    result = trainer.compute_batch_logps(records)

    for value in result.values():
        assert value.shape == (len(records),)
        assert torch.isfinite(value).all()


def test_compute_batch_logps_policy_has_gradients(
    trainer,
    records,
):

    result = trainer.compute_batch_logps(records)

    result["policy_chosen_logps"].sum().backward()

    assert any(
        parameter.grad is not None
        for parameter in trainer.policy_model.parameters()
    )


def test_compute_batch_logps_reference_has_no_gradients(
    trainer,
    records,
):

    result = trainer.compute_batch_logps(records)

    assert result["reference_chosen_logps"].requires_grad is False
    assert result["reference_rejected_logps"].requires_grad is False

    for parameter in trainer.reference_model.parameters():
        assert parameter.grad is None


# ============================================================
# 12. DPO Train Step
# ============================================================

def test_train_step_returns_required_metrics(
    trainer,
    records,
):

    metrics = trainer.train_step(records)

    required_keys = {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "gradient_norm",
    }

    assert required_keys.issubset(metrics.keys())


def test_train_step_returns_finite_metrics(
    trainer,
    records,
):

    metrics = trainer.train_step(records)

    for value in metrics.values():
        assert torch.isfinite(torch.tensor(value))


def test_train_step_updates_policy_parameters(
    trainer,
    records,
):

    before = [
        parameter.detach().clone()
        for parameter in trainer.policy_model.parameters()
    ]

    trainer.train_step(records)

    after = list(trainer.policy_model.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_train_step_does_not_update_reference_parameters(
    trainer,
    records,
):

    before = [
        parameter.detach().clone()
        for parameter in trainer.reference_model.parameters()
    ]

    trainer.train_step(records)

    after = list(trainer.reference_model.parameters())

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_train_step_increments_optimizer_steps(
    trainer,
    records,
):

    trainer.train_step(records)

    assert trainer.optimizer_steps == 1


def test_train_step_rejects_invalid_loss_scale(
    trainer,
    records,
):

    with pytest.raises(ValueError):
        trainer.train_step(records, loss_scale=0)


def test_train_step_rejects_non_numeric_loss_scale(
    trainer,
    records,
):

    with pytest.raises(TypeError):
        trainer.train_step(records, loss_scale="invalid")


def test_train_step_rejects_invalid_zero_grad(
    trainer,
    records,
):

    with pytest.raises(TypeError):
        trainer.train_step(records, zero_grad=1)


def test_train_step_rejects_invalid_optimizer_step(
    trainer,
    records,
):

    with pytest.raises(TypeError):
        trainer.train_step(records, optimizer_step=1)


def test_train_step_supports_gradient_accumulation(
    trainer,
    records,
):

    first_batch = records[:1]
    second_batch = records[1:]

    first_metrics = trainer.train_step(
        first_batch,
        loss_scale=0.5,
        zero_grad=True,
        optimizer_step=False,
    )

    assert trainer.optimizer_steps == 0

    second_metrics = trainer.train_step(
        second_batch,
        loss_scale=0.5,
        zero_grad=False,
        optimizer_step=True,
    )

    assert trainer.optimizer_steps == 1
    assert torch.isfinite(torch.tensor(first_metrics["loss"]))
    assert torch.isfinite(torch.tensor(second_metrics["loss"]))


# ============================================================
# 13. DPO Epoch Training
# ============================================================

def test_train_epoch_returns_expected_metrics(
    trainer,
    records,
):

    metrics = trainer.train_epoch(
        records,
        batch_size=1,
        shuffle=False,
    )

    required_keys = {
        "loss",
        "preference_accuracy",
        "mean_chosen_reward",
        "mean_rejected_reward",
        "mean_reward_margin",
        "gradient_norm",
    }

    assert required_keys.issubset(metrics.keys())


def test_train_epoch_returns_finite_metrics(
    trainer,
    records,
):

    metrics = trainer.train_epoch(
        records,
        batch_size=1,
        shuffle=False,
    )

    for value in metrics.values():
        assert torch.isfinite(torch.tensor(value))


def test_train_epoch_updates_training_history(
    trainer,
    records,
):

    trainer.train_epoch(
        records,
        batch_size=1,
        shuffle=False,
    )

    assert len(trainer.training_history) == 1


def test_train_epoch_rejects_empty_dataset(trainer):

    with pytest.raises(ValueError):
        trainer.train_epoch([])


def test_train_epoch_rejects_invalid_batch_size(
    trainer,
    records,
):

    with pytest.raises(ValueError):
        trainer.train_epoch(
            records,
            batch_size=0,
        )


def test_train_epoch_rejects_non_integer_batch_size(
    trainer,
    records,
):

    with pytest.raises(TypeError):
        trainer.train_epoch(
            records,
            batch_size=1.5,
        )


def test_train_epoch_supports_partial_final_batch(
    trainer,
    records,
):

    dataset = records + [
        {
            "prompt": "Explain NLP: ",
            "chosen": "Natural language processing.",
            "rejected": "No explanation.",
        }
    ]

    metrics = trainer.train_epoch(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_train_epoch_uses_gradient_accumulation(
    policy_model,
    reference_model,
    tokenizer,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        learning_rate=1e-3,
        gradient_accumulation_steps=2,
    )

    dataset = [
        {
            "prompt": "Prompt one: ",
            "chosen": "Chosen one.",
            "rejected": "Rejected one.",
        },
        {
            "prompt": "Prompt two: ",
            "chosen": "Chosen two.",
            "rejected": "Rejected two.",
        },
        {
            "prompt": "Prompt three: ",
            "chosen": "Chosen three.",
            "rejected": "Rejected three.",
        },
        {
            "prompt": "Prompt four: ",
            "chosen": "Chosen four.",
            "rejected": "Rejected four.",
        },
    ]

    trainer.train_epoch(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 2


def test_train_epoch_accumulation_handles_partial_group(
    policy_model,
    reference_model,
    tokenizer,
):

    trainer = DPOTrainer(
        policy_model,
        reference_model,
        tokenizer,
        gradient_accumulation_steps=2,
    )

    dataset = [
        {
            "prompt": "Prompt one: ",
            "chosen": "Chosen one.",
            "rejected": "Rejected one.",
        },
        {
            "prompt": "Prompt two: ",
            "chosen": "Chosen two.",
            "rejected": "Rejected two.",
        },
        {
            "prompt": "Prompt three: ",
            "chosen": "Chosen three.",
            "rejected": "Rejected three.",
        },
    ]

    trainer.train_epoch(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    assert trainer.optimizer_steps == 2


# ============================================================
# 14. DPO Checkpoint
# ============================================================

def test_save_checkpoint_creates_file(
    trainer,
    records,
    tmp_path,
):

    trainer.train_epoch(records)

    checkpoint_path = (
        tmp_path / "checkpoints" / "dpo_checkpoint.pt"
    )

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=1,
    )

    assert checkpoint_path.exists()


def test_save_checkpoint_contains_required_fields(
    trainer,
    tmp_path,
):

    checkpoint_path = tmp_path / "dpo_checkpoint.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "epoch",
        "optimizer_steps",
        "policy_model_state_dict",
        "optimizer_state_dict",
        "training_history",
    }

    assert required_keys.issubset(checkpoint.keys())
    assert checkpoint["epoch"] == 5
    assert checkpoint["optimizer_steps"] == 0


# ============================================================
# 15. End-to-End DPO Pipeline
# ============================================================

def test_complete_dpo_pipeline(
    trainer,
    records,
    tmp_path,
):

    # Calculate chosen/rejected log probabilities.
    logps = trainer.compute_batch_logps(records)

    assert len(logps["policy_chosen_logps"]) == len(records)

    # Perform a complete training epoch.
    metrics = trainer.train_epoch(
        records,
        batch_size=1,
        shuffle=False,
    )

    assert "loss" in metrics
    assert "preference_accuracy" in metrics

    # Confirm reference model is frozen.
    for parameter in trainer.reference_model.parameters():
        assert parameter.requires_grad is False

    # Confirm optimizer steps.
    assert trainer.optimizer_steps == 2

    # Save checkpoint.
    checkpoint_path = tmp_path / "dpo_final.pt"

    trainer.save_checkpoint(
        str(checkpoint_path),
        epoch=1,
    )

    assert checkpoint_path.exists()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["epoch"] == 1
    assert checkpoint["optimizer_steps"] == 2
    assert len(checkpoint["training_history"]) == 1

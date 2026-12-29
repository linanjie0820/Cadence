"""CPU regression for an interrupted run. Uses tiny local tensors only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from transformers import TrainingArguments, set_seed

from simulst.streaming.train import STTrainer, MarkComplete, validate_resume


class ToyModel(torch.nn.Module):
    accepts_loss_kwargs = True

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.fixed = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.offline = SimpleNamespace(
            cfg={"training": {"optimizer": {"betas": [0.9, 0.95], "eps": 1e-8, "fused": False}}}
        )

    def optimizer_groups(self):
        return [{"params": list(self.layer.parameters()), "lr": 0.001}]

    def forward(self, x, labels, num_items_in_batch=None):
        err = self.layer(x).flatten() * self.fixed - labels
        return {"loss": err.square().mean()}


class Interrupt(MarkComplete):
    def on_save(self, args, state, control, **kwargs):
        super().on_save(args, state, control, **kwargs)
        if state.global_step == 1:
            control.should_training_stop = True


def run(output, callback, resume=None):
    set_seed(42)
    model = ToyModel()
    dataset = [{"x": torch.tensor([float(k), 1.0]), "labels": float(k)} for k in range(5)]
    args = TrainingArguments(
        output_dir=str(output), use_cpu=True, num_train_epochs=1, per_device_train_batch_size=2,
        save_strategy="steps", save_steps=1, report_to=[], disable_tqdm=True, seed=42,
    )
    trainer = STTrainer(
        model=model, args=args, train_dataset=dataset, callbacks=[callback("test-run")]
    )
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    return model.state_dict(), trainer.state.global_step


def check(root):
    reference, steps = run(root / "reference", MarkComplete)
    output = root / "interrupted"
    _, stopped_at = run(output, Interrupt)
    assert stopped_at == 1 and steps > 1
    checkpoint = output / "checkpoint-1"
    try:
        validate_resume(checkpoint, output, "wrong-view", 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched run identity was accepted")
    validate_resume(checkpoint, output, "test-run", 1)
    resumed, finished_at = run(output, MarkComplete, checkpoint)
    assert finished_at == steps
    for key in reference:
        torch.testing.assert_close(reference[key], resumed[key], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        check(Path(folder))
    print("Interrupted and uninterrupted weights match")

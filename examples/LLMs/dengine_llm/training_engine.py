from typing import Literal, Dict

import torch
from torch import Tensor
from torch.nn import Module
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from transformers import TrainingArguments, Trainer
from accelerate import PartialState

from dengine.dataset import SupervisedDataset
from dengine.models import ModuleBase
from dengine.training_strategies.decorators import register_local_training
from dengine.training_strategies.local_update_strategy import EarlyStoppingBase, training_step_output

from .datasets import text_data_collator, LOSS_MASK_VALUE
from .models import HF_Transformers_LLM

PartialState()


@register_local_training()
class HF_Transformers_LLM_TrainingEngine(EarlyStoppingBase):
    def __init__(self, *args, lr: float = 2e-4, gradient_accumulation_steps: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self._lr = lr
        self._grad_accum = gradient_accumulation_steps

    def train(self, model: HF_Transformers_LLM, current_time: float) -> ModuleBase:
        self.callback.on_local_training_start(current_time)
        if len(self._training_data) == 0:
            return model

        training_args = TrainingArguments(
            per_device_train_batch_size=self._training_batch_size,
            gradient_accumulation_steps=self._grad_accum,
            num_train_epochs=self._local_epochs,
            learning_rate=self._lr,
            remove_unused_columns=False,
            save_strategy="no",
            report_to="none",
            logging_strategy="no",
            disable_tqdm=not self.verbose,
        )
        pad_id, eos_id = model.tokenizer.pad_token_id, model.tokenizer.eos_token_id
        trainer = Trainer(
            model=model.lora,
            train_dataset=self._training_data,
            data_collator=lambda batch: text_data_collator(batch, pad_id, eos_id),
            args=training_args,
        )
        train_output = trainer.train()

        self.callback.on_local_training_end(
            current_time,
            training_data=self._training_data,
            validation_data=self._validation_data,
            training_loss=train_output.training_loss,
        )
        return model

    def training_step(self, net: Module, optimizer: Optimizer, *args) -> training_step_output:
        raise NotImplementedError()

    # ...................................... #
    # VALIDATION AND METRICS
    # ...................................... #
    @torch.no_grad()
    def compute_loss_in_production(
        self,
        model: HF_Transformers_LLM,
        data: SupervisedDataset,
    ) -> Dict[Literal["output", "loss"], Tensor]:
        net = model.lora
        was_training = net.training
        net.eval()

        pad_id, eos_id = model.tokenizer.pad_token_id, model.tokenizer.eos_token_id
        loader = DataLoader(
            data,
            batch_size=self._validation_batch_size,
            shuffle=False,
            collate_fn=lambda batch: text_data_collator(batch, pad_id, eos_id),
        )
        dev = next(net.parameters()).device

        token_logps = []
        nll_sum, n_tokens = 0.0, 0
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            logits = net(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits

            # Next-token prediction: logits at t predict the label at t+1
            shift_logits = logits[:, :-1].float()
            shift_labels = batch["labels"][:, 1:]
            mask = shift_labels != LOSS_MASK_VALUE

            # (B, L-1) log p(target token); 0 at ignored positions
            logp = -F.cross_entropy(
                shift_logits.transpose(1, 2), shift_labels,
                ignore_index=LOSS_MASK_VALUE, reduction="none",
            )
            # Accumulate NLL over all real tokens, as the HF Trainer does
            nll_sum += float(-(logp * mask).sum())
            n_tokens += int(mask.sum())

            token_logps.append(logp.cpu())

        net.train(was_training)
        token_logps = pad_sequence([row for logp in token_logps for row in logp], batch_first=True)
        # Token-level mean NLL (same averaging as the training loss)
        loss = torch.tensor([nll_sum / max(n_tokens, 1)])
        return {"output": token_logps, "loss": loss}

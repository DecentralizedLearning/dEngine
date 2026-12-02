from dataclasses import dataclass

import torch
from torch import device
from torch.utils.data import Subset
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModelForCausalLM,
    prepare_model_for_kbit_training,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationMixin,
    TokenizersBackend,
)

from dengine.models import ModuleBase
from dengine.models.decorators import register_model


@dataclass
class LLM:
    tokenizer: TokenizersBackend
    model: GenerationMixin
    lora: PeftModelForCausalLM

    @classmethod
    def from_model(cls, model: GenerationMixin, tokenizer: TokenizersBackend):
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
        )
        return LLM(model=model, tokenizer=tokenizer, lora=get_peft_model(model, lora_config))  # type: ignore


@register_model()
class HF_Transformers_LLM(ModuleBase):
    def __init__(
        self,
        dataset: Subset,
        model_name: str = "Qwen/Qwen3-0.6B",
        quantized: bool = False,
        *args,
        **kwargs
    ):
        super().__init__(dataset, *args, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="cpu",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ) if quantized else None,
        )
        if quantized:
            model = prepare_model_for_kbit_training(model)
        self._llm = LLM.from_model(model, tokenizer)

    @property
    def lora(self) -> PeftModelForCausalLM:
        return self._llm.lora

    @property
    def tokenizer(self) -> TokenizersBackend:
        return self._llm.tokenizer

    def to(self, device: device):
        self._llm.lora.to(device)
        return self

    def state_dict(self, *args, **kwargs):
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self._llm.lora).items()}

    def load_state_dict(self, value, *args, **kwargs):
        dev = next(self._llm.lora.parameters()).device
        return set_peft_model_state_dict(self._llm.lora, {k: v.to(dev) for k, v in value.items()})

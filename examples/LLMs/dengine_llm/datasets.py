import os
from functools import lru_cache
from typing import Any, Dict, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from transformers import AutoTokenizer

from dengine.dataset import SupervisedDataset, NamedSupervisedDatasetCollection
from dengine.dataset.decorators import register_dataset


LOSS_MASK_VALUE = -100
PROMPT_TEMPLATE = "{}\nAnswer:\n"


def text_data_collator(
    batch: Sequence[Tuple[Tensor, Any]],
    pad_token_id: int,
    eos_token_id: int,
) -> Dict[str, Tensor]:
    X, Y = [], []
    for _x, _y in batch:
        _x = torch.as_tensor(_x)
        _x = _x[_x != pad_token_id]

        _y = torch.as_tensor(_y)
        _y = _y[_y != pad_token_id]
        _y = torch.cat([_y, _y.new_tensor([eos_token_id])])

        X.append(torch.cat([_x, _y]))
        Y.append(torch.cat([
            torch.full_like(_x, LOSS_MASK_VALUE),
            _y
        ]))

    X = pad_sequence(X, batch_first=True, padding_value=pad_token_id).long()
    attention_mask = (X != pad_token_id).long()
    labels = pad_sequence(Y, batch_first=True, padding_value=LOSS_MASK_VALUE).long()
    return {"input_ids": X, "attention_mask": attention_mask, "labels": labels}


@lru_cache(maxsize=None)
def _get_tokenizer(name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    return tokenizer


def _load_and_tokenize_hf_dataset(
    *args,
    data_key: str,
    targets_key: str,
    tokenizer_pretrained_model_name_or_path: str,
    tokenizer_max_length: int = 512,
    hf_datasets_path: str,
    hf_cache_dir: str | None = None,
    hf_datasets_name: str | None = None,
    hf_datasets_split: str = "train",
    hf_datasets_revision: str | None = None,
    custom_split_name: str | None = None,   # split to load before train_test_split
    custom_split_test_size: float | None = None,
    custom_split_seed: int = 42,
    tokenizer_batch_size: int = 1000,
    tokenize_num_proc: int | None = None,
    max_samples: int | None = None,         # cap on rows kept (random subset), None = keep all
    max_samples_seed: int = 42,
    **kwargs,
):
    tokenizer = _get_tokenizer(tokenizer_pretrained_model_name_or_path)

    dataset = load_dataset(
        hf_datasets_path,
        hf_datasets_name,
        split=hf_datasets_split,
        cache_dir=hf_cache_dir,
        revision=hf_datasets_revision
    )
    if custom_split_test_size is not None:
        assert custom_split_name is not None
        dataset = dataset.train_test_split(test_size=custom_split_test_size, seed=custom_split_seed)[custom_split_name]

    if max_samples is not None and len(dataset) > max_samples:
        dataset = dataset.shuffle(seed=max_samples_seed).select(range(max_samples))

    def _tokenize(batch):
        def enc(texts):
            return tokenizer(
                [str(t) for t in texts],
                truncation=True,
                max_length=tokenizer_max_length,
                padding="max_length",
            )["input_ids"]
        prompts = [PROMPT_TEMPLATE.format(t) for t in batch[data_key]]
        return {"data": enc(prompts), "targets": enc(batch[targets_key])}

    dataset = dataset.map(
        _tokenize,
        batched=True,
        batch_size=tokenizer_batch_size,
        num_proc=tokenize_num_proc or min(8, os.cpu_count() or 1),
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {hf_datasets_path}",
    )
    tensors = dataset.with_format("torch")[:]

    return SupervisedDataset(
        data=tensors["data"],
        targets=tensors["targets"],
    )


@register_dataset()
def load_en_finqa(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="TheFinAI/en-finqa",
        data_key="query",
        targets_key="answer",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train" if train else "test",
        **kwargs,
    )


@register_dataset()
def load_legalbench(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    name: str = "abercrombie",
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="nguha/legalbench",
        hf_datasets_name=name,
        data_key="text",
        targets_key="answer",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train" if train else "test",
        **kwargs,
    )


@register_dataset()
def load_convfinqa(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="AdaptLLM/finance-tasks",
        hf_datasets_name="ConvFinQA",
        data_key="input",
        targets_key="label",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="test",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        **kwargs,
    )


@register_dataset()
def load_medalpaca(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="medalpaca/medical_meadow_medical_flashcards",
        data_key="input",
        targets_key="output",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        **kwargs,
    )


@register_dataset()
def load_finance_alpaca(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="gbharti/finance-alpaca",
        data_key="instruction",
        targets_key="output",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        **kwargs,
    )


@register_dataset()
def load_trendyol_cybersecurity(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset",
        data_key="user",
        targets_key="assistant",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        **kwargs,
    )


@register_dataset()
def load_sql_create_context(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="b-mc2/sql-create-context",
        data_key="question",
        targets_key="answer",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        **kwargs,
    )


@register_dataset()
def load_camel_physics(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="camel-ai/physics",
        data_key="message_1",
        targets_key="message_2",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        hf_datasets_revision="refs/convert/parquet",
        **kwargs,
    )


@register_dataset()
def load_camel_math(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="camel-ai/math",
        data_key="message_1",
        targets_key="message_2",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        hf_datasets_revision="refs/convert/parquet",
        **kwargs,
    )


@register_dataset()
def load_camel_chemistry(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="camel-ai/chemistry",
        data_key="message_1",
        targets_key="message_2",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        hf_datasets_revision="refs/convert/parquet",
        **kwargs,
    )


@register_dataset()
def load_camel_biology(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> SupervisedDataset:
    return _load_and_tokenize_hf_dataset(
        *args,
        hf_datasets_path="camel-ai/biology",
        data_key="message_1",
        targets_key="message_2",
        tokenizer_pretrained_model_name_or_path=tokenizer_pretrained_model_name_or_path,
        hf_cache_dir=output_path,
        hf_datasets_split="train",
        custom_split_name="train" if train else "test",
        custom_split_test_size=0.1,
        hf_datasets_revision="refs/convert/parquet",
        **kwargs,
    )


@register_dataset()
def load_domain_instruction_mix(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    **kwargs,
) -> NamedSupervisedDatasetCollection:
    return NamedSupervisedDatasetCollection({
        "TheFinAI/en-finqa": load_en_finqa(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        # "nguha/legalbench": load_legalbench(
        #     train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        # ),
        "AdaptLLM/ConvFinQA": load_convfinqa(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "medalpaca/medical_meadow_medical_flashcards": load_medalpaca(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "gbharti/finance-alpaca": load_finance_alpaca(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset": load_trendyol_cybersecurity(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "b-mc2/sql-create-context": load_sql_create_context(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "camel-ai/physics": load_camel_physics(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "camel-ai/math": load_camel_math(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "camel-ai/chemistry": load_camel_chemistry(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
        "camel-ai/biology": load_camel_biology(
            train, output_path, tokenizer_pretrained_model_name_or_path, *args, **kwargs
        ),
    })


@register_dataset()
def load_domain_instruction_mix_tiny(
    train: bool,
    output_path: str,
    tokenizer_pretrained_model_name_or_path: str,
    *args,
    max_samples: int | None = None,
    tokenizer_max_length: int = 256,
    **kwargs,
) -> NamedSupervisedDatasetCollection:
    if max_samples is None:
        max_samples = 4500 if train else 1000
    return load_domain_instruction_mix(  # type: ignore
        train,
        output_path,
        tokenizer_pretrained_model_name_or_path,
        *args,
        max_samples=max_samples,
        tokenizer_max_length=tokenizer_max_length,
        **kwargs,
    )

"""
Fine-tune a BERT model for resume NER using the weakly labeled dataset.

Usage:
    python -m src.model.train --config config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from datasets import Dataset, DatasetDict
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BERT for resume NER")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="Optional override for training CoNLL file",
    )
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def read_conll(path: Path) -> Dict[str, List[List[str]]]:
    tokens_batch: List[List[str]] = []
    labels_batch: List[List[str]] = []
    tokens: List[str] = []
    labels: List[str] = []

    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                if tokens:
                    tokens_batch.append(tokens)
                    labels_batch.append(labels)
                    tokens, labels = [], []
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            token, label = parts[0], parts[-1]
            tokens.append(token)
            labels.append(label)
    if tokens:
        tokens_batch.append(tokens)
        labels_batch.append(labels)
    return {"tokens": tokens_batch, "ner_tags": labels_batch}


def build_label_list(entities: List[str]) -> List[str]:
    labels = ["O"]
    for ent in entities:
        labels.append(f"B-{ent}")
        labels.append(f"I-{ent}")
    return labels


def encode_labels(dataset: Dataset, label_to_id: Dict[str, int]) -> Dataset:
    def map_labels(example):
        example["ner_tags"] = [label_to_id[label] for label in example["ner_tags"]]
        return example

    return dataset.map(map_labels)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 1337)))

    weak_dir = Path(config["weak_labels_output_dir"]).expanduser().resolve()
    train_path = Path(args.train_file or (weak_dir / "train.conll"))
    val_path = Path(args.val_file or (weak_dir / "val.conll"))
    test_path = Path(args.test_file or (weak_dir / "test.conll"))

    train_data = Dataset.from_dict(read_conll(train_path))
    val_data = Dataset.from_dict(read_conll(val_path))
    test_data = Dataset.from_dict(read_conll(test_path))
    dataset = DatasetDict(train=train_data, validation=val_data, test=test_data)

    label_list = build_label_list(config["entities"])
    label_to_id = {label: idx for idx, label in enumerate(label_list)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    def label_encoder(example):
        example["ner_tags"] = [label_to_id[label] for label in example["ner_tags"]]
        return example

    dataset = dataset.map(label_encoder)

    tokenizer = AutoTokenizer.from_pretrained(config["model"]["pretrained_model_name"])

    b_to_i_label = {}
    for label in label_list:
        if label.startswith("B-"):
            b_to_i_label[label_to_id[label]] = label_to_id[label.replace("B-", "I-")]

    max_length = int(config["model"].get("max_length", 256))

    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=max_length,
        )
        labels = []
        for i in range(len(examples["tokens"])):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            prev_word_id = None
            label_ids = []
            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(-100)
                else:
                    label = examples["ner_tags"][i][word_id]
                    if word_id != prev_word_id:
                        label_ids.append(label)
                    else:
                        label_ids.append(b_to_i_label.get(label, label))
                prev_word_id = word_id
            labels.append(label_ids)
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    tokenized_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        config["model"]["pretrained_model_name"],
        num_labels=len(label_list),
        id2label=id_to_label,
        label2id=label_to_id,
    )

    training_args = TrainingArguments(
        output_dir=config["model"]["output_dir"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(config["model"]["learning_rate"]),
        per_device_train_batch_size=int(config["model"]["train_batch_size"]),
        per_device_eval_batch_size=int(config["model"]["eval_batch_size"]),
        num_train_epochs=int(config["model"]["num_train_epochs"]),
        weight_decay=float(config["model"]["weight_decay"]),
        warmup_ratio=float(config["model"].get("warmup_ratio", 0.1)),
        gradient_accumulation_steps=int(
            config["model"].get("gradient_accumulation_steps", 1)
        ),
        logging_dir=str(Path(config["model"]["output_dir"]) / "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        true_predictions = []
        true_labels = []

        for prediction, label in zip(predictions, labels):
            pred_list = []
            label_list_seq = []
            for pred, lab in zip(prediction, label):
                if lab == -100:
                    continue
                pred_list.append(id_to_label[pred])
                label_list_seq.append(id_to_label[lab])
            true_predictions.append(pred_list)
            true_labels.append(label_list_seq)

        precision = precision_score(true_labels, true_predictions)
        recall = recall_score(true_labels, true_predictions)
        f1 = f1_score(true_labels, true_predictions)
        return {"precision": precision, "recall": recall, "f1": f1}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate(tokenized_dataset["test"])
    logger.info("Test metrics: %s", metrics)


if __name__ == "__main__":
    main()

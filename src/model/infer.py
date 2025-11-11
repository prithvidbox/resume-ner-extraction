"""
Inference helper to run a trained resume NER model on new documents.

Usage:
    python -m src.model.infer --model_dir artifacts/model --resume_path sample.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from pdfminer.high_level import extract_text
from transformers import AutoModelForTokenClassification, AutoTokenizer


logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the trained NER model")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to fine-tuned model directory")
    parser.add_argument(
        "--resume_path",
        type=str,
        default=None,
        help="Path to a resume file (.txt or .pdf)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Raw text to analyze (takes precedence over --resume_path)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Number of whitespace tokens per batch window",
    )
    return parser.parse_args()


def load_resume_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_text(str(path)) or ""
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_tokens(tokens: List[str], chunk_size: int) -> List[List[str]]:
    return [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]


def aggregate_entities(tokens: List[str], labels: List[str]) -> Dict[str, List[str]]:
    entities: Dict[str, List[str]] = {}
    current_tokens: List[str] = []
    current_label: str | None = None

    def flush():
        nonlocal current_tokens, current_label
        if current_label and current_tokens:
            entities.setdefault(current_label, []).append(" ".join(current_tokens))
        current_tokens = []
        current_label = None

    for token, label in zip(tokens, labels):
        if label == "O":
            flush()
            continue
        prefix, ent = label.split("-", 1)
        if prefix == "B" or ent != current_label:
            flush()
            current_label = ent
            current_tokens = [token]
        else:
            current_tokens.append(token)
    flush()
    return entities


def predict(model, tokenizer, tokens: List[str]) -> List[str]:
    batch = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=tokenizer.model_max_length,
    )
    with torch.no_grad():
        outputs = model(**batch)
    predictions = outputs.logits.argmax(dim=-1)[0].tolist()
    word_ids = batch.word_ids(batch_index=0)

    labels = []
    prev_word_id = None
    for pred, word_id in zip(predictions, word_ids):
        if word_id is None or word_id == prev_word_id:
            continue
        labels.append(model.config.id2label[pred])
        prev_word_id = word_id
    return labels


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.eval()

    if args.text:
        text = args.text
    elif args.resume_path:
        text = load_resume_text(Path(args.resume_path))
    else:
        raise ValueError("Provide either --text or --resume_path")

    tokens = TOKEN_RE.findall(text)
    if not tokens:
        logger.warning("No tokens extracted from the input.")
        return

    entities: Dict[str, List[str]] = {}
    for chunk in chunk_tokens(tokens, args.max_tokens):
        labels = predict(model, tokenizer, chunk)
        chunk_entities = aggregate_entities(chunk[: len(labels)], labels)
        for key, values in chunk_entities.items():
            entities.setdefault(key, []).extend(values)

    print(json.dumps(entities, indent=2))


if __name__ == "__main__":
    main()

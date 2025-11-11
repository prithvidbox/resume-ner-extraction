# Resume NER Pipeline

This repository prepares a weakly supervised dataset from PDF resumes and fine-tunes a BERT model for Named Entity Recognition (NER). The full workflow is:

1. Convert PDF resumes into plain text (`src/data/pdf_to_text.py`)
2. Apply weak labeling heuristics to build BIO-formatted data (`src/data/weak_labeler.py`)
3. Fine-tune BERT on the generated dataset (`src/model/train.py`)
4. Run inference on new resumes (`src/model/infer.py`)

## Data

Sample resumes are **not** versioned with the repository (see `.gitignore`). Place your PDF corpus under `data/data/` with any folder structure (industry, role, etc.). The scripts will mirror that layout when writing extracted text and labels.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default configuration is stored in `config.yaml`. Adjust the paths (especially `raw_pdf_dir`, `text_output_dir`, and `weak_labels_output_dir`) if you move data around.

## 1. Convert PDFs to Text

```bash
python -m src.data.pdf_to_text --config config.yaml
```

Useful flags:
- `--limit 50` to process only the first 50 PDFs
- `--overwrite` to regenerate files even if the `.txt` already exists

Text files are written under `artifacts/text/` mirroring the PDF directory tree.

## 2. Generate Weak Labels

```bash
python -m src.data.weak_labeler --config config.yaml
```

This script uses:
- Regex rules for `EMAIL` and `PHONE`
- Header heuristics for `NAME`
- A skills gazetteer from `resources/skills.txt` for `SKILL`

Outputs:
- `artifacts/ner/train.conll`
- `artifacts/ner/val.conll`
- `artifacts/ner/test.conll`

Tune heuristics by editing `resources/skills.txt` or extending `annotate_resume` in the script.

## 3. Fine-Tune BERT

```bash
python -m src.model.train --config config.yaml
```

Key hyper-parameters live under the `model` section of `config.yaml`. The trainer automatically evaluates on the validation set each epoch and keeps the best checkpoint in `artifacts/model/`.

## 4. Inference

```bash
python -m src.model.infer --model_dir artifacts/model --resume_path sample_resume.pdf
```

Use `--text "raw resume text"` to bypass file loading. The script prints a JSON blob with extracted entities:

```json
{
  "NAME": ["JOHN DOE"],
  "EMAIL": ["john@example.com"],
  "PHONE": ["+1 555 123 4567"],
  "SKILL": ["python", "machine learning"]
}
```

## Extending the Project

- Add more entity types by editing `config.yaml` and updating the heuristics.
- Swap the base model by changing `model.pretrained_model_name`.
- Improve labeling quality by incorporating third-party parsers or distant supervision rules (companies, education, etc.).

Happy experimenting!

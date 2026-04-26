from __future__ import annotations

import argparse
import csv
import pathlib
from collections import Counter
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .ml_model import FEATURE_COLUMNS

VALID_STATES = {"focado", "frustrado", "cansado", "sobrecarregado", "neutro"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etw-train-model",
        description="Treina modelo supervisionado de estado emocional a partir de CSVs rotulados.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Arquivos CSV de entrada com coluna user_label (ou label).",
    )
    parser.add_argument(
        "--output",
        default="models/state_model.joblib",
        help="Caminho de saida do artefato do modelo.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporcao para validacao.")
    parser.add_argument("--seed", type=int, default=42, help="Seed de reproducibilidade.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    rows = _load_rows(args.input)
    if not rows:
        print("Erro: nenhum dado rotulado encontrado. Preencha user_label nos CSVs.")
        return 2

    x = np.array([[row[col] for col in FEATURE_COLUMNS] for row in rows], dtype=np.float32)
    y = np.array([row["label"] for row in rows], dtype=object)

    counts = Counter(y)
    if len(counts) < 2:
        print("Erro: pelo menos 2 classes sao necessarias para treino.")
        print(f"Classes detectadas: {dict(counts)}")
        return 2

    n_classes = len(counts)
    n_samples = len(y)
    min_count = min(counts.values())
    stratify = y if min_count >= 2 else None
    if stratify is None:
        print("Aviso: algumas classes tem menos de 2 exemplos; treino sem estratificacao.")
    elif not _split_supports_stratify(n_samples=n_samples, n_classes=n_classes, test_size=args.test_size):
        print("Aviso: dataset pequeno para split estratificado com esse test-size; usando split sem estratificacao.")
        stratify = None

    used_holdout = True
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=stratify,
        )
    except ValueError as exc:
        print(f"Aviso: nao foi possivel criar holdout ({exc}).")
        print("Treinando com 100% dos dados e avaliando no proprio conjunto.")
        x_train, x_test, y_train, y_test = x, x, y, y
        used_holdout = False

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        random_state=args.seed,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)

    print("\nResumo do treino")
    print(f"- amostras totais: {len(rows)}")
    print(f"- treino: {len(y_train)}")
    print(f"- validacao: {len(y_test)}")
    print(f"- holdout real: {'sim' if used_holdout else 'nao'}")
    print(f"- classes: {dict(counts)}")
    print(f"- accuracy: {acc:.4f}")

    labels_sorted = sorted(VALID_STATES)
    print("\nClassification report")
    print(classification_report(y_test, y_pred, labels=labels_sorted, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    print("Confusion matrix (labels ordem alfabetica)")
    print(labels_sorted)
    print(cm)

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(model.classes_),
        "trained_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "version": "1.0.0",
        "label_source": "user_label",
    }
    joblib.dump(artifact, out_path)

    print(f"\nModelo salvo em: {out_path}")
    print("Uso no app: etw-prototype --ml --model-path <arquivo.joblib>")
    return 0


def _load_rows(paths: list[str]) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []

    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                label = _normalize_label(raw.get("user_label") or raw.get("label") or "")
                if label not in VALID_STATES:
                    continue

                sample: dict[str, float | str] = {"label": label}
                try:
                    for col in FEATURE_COLUMNS:
                        sample[col] = float(raw[col])
                except (KeyError, ValueError, TypeError):
                    continue

                rows.append(sample)

    return rows


def _normalize_label(label: str) -> str:
    value = label.strip().lower()
    aliases = {
        "focused": "focado",
        "frustrated": "frustrado",
        "tired": "cansado",
        "overloaded": "sobrecarregado",
        "neutral": "neutro",
    }
    return aliases.get(value, value)


def _split_supports_stratify(n_samples: int, n_classes: int, test_size: float) -> bool:
    if test_size <= 0:
        return False

    if test_size < 1:
        n_test = int(round(n_samples * test_size))
    else:
        n_test = int(test_size)

    n_test = max(1, min(n_test, n_samples - 1))
    n_train = n_samples - n_test
    return n_test >= n_classes and n_train >= n_classes


if __name__ == "__main__":
    raise SystemExit(main())

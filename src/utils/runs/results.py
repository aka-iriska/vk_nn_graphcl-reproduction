import csv
from pathlib import Path

import numpy as np
import torch
import torch_geometric

from utils.config import Config

# по этим полям строка считается результатом того же самого запуска
KEY = ("dataset", "variant", "seed", "epoch")
TYPES = {"seed": int, "epoch": int, "accuracy": float, "loss": float}


def environment_info(device: str) -> dict:
    """Устройство и версии библиотек для строки результата."""
    on_gpu = device.startswith("cuda")
    device_name = torch.cuda.get_device_name() if on_gpu else "cpu"

    info = {
        "device": device_name,
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
    }
    return info


def make_row(config: Config, variant: str, epoch: int, **values) -> dict:
    """Строка результата с ключом запуска."""
    key = {"dataset": config.dataset, "variant": variant, "seed": config.seed, "epoch": epoch}

    row = {**key, **values}
    return row


def parse_row(row: dict) -> dict:
    """Переводит числовые поля строки CSV из текста в числа."""
    parsed = {}
    for name, value in row.items():
        convert = TYPES.get(name, str)
        parsed[name] = convert(value)

    return parsed


def load_results(path: str | Path) -> list[dict]:
    """Читает CSV; отсутствующий файл даёт пустой список."""
    path = Path(path)
    if not path.exists():
        return []

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = [parse_row(row) for row in reader]

    return rows


def row_key(row: dict) -> tuple:
    """Ключ строки для поиска повторов."""
    key = tuple(row[name] for name in KEY)
    return key


def save_results(path: str | Path, rows: list[dict]) -> None:
    """Добавляет строки в CSV, заменяя строки с тем же датасетом, вариантом, seed и эпохой."""
    path = Path(path)
    old_rows = load_results(path)

    # новые строки идут последними и поэтому заменяют старые
    merged = {row_key(row): row for row in old_rows + rows}
    if not merged:
        return

    ordered = [merged[key] for key in sorted(merged)]
    all_names = [name for row in ordered for name in row]
    fields = list(dict.fromkeys(all_names))

    # запись идёт во временный файл, чтобы прерывание не испортило готовые результаты
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered)

    temporary.replace(path)


def summarize(rows: list[dict]) -> list[dict]:
    """Среднее и стандартное отклонение точности по seed, в процентах."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        group_key = (row["dataset"], row["variant"], row["epoch"])
        groups.setdefault(group_key, []).append(row)

    summary = []
    for group_key, group in sorted(groups.items()):
        dataset, variant, epoch = group_key
        accuracies = np.array([row["accuracy"] for row in group])
        percents = 100 * accuracies

        # несколько устройств в одной группе означают, что сравнивать числа нужно осторожно
        devices = {row.get("device", "") for row in group}
        device_list = ", ".join(sorted(devices))

        item = {
            "dataset": dataset,
            "variant": variant,
            "epoch": epoch,
            "mean": float(percents.mean()),
            "std": float(percents.std()),
            "runs": len(group),
            "devices": device_list,
        }
        summary.append(item)

    return summary


def format_score(item: dict) -> str:
    """Среднее и разброс из строки summarize."""
    return f"{item['mean']:.2f} ± {item['std']:.2f}"


def markdown_line(cells: list) -> str:
    """Строка Markdown-таблицы."""
    texts = [str(cell) for cell in cells]
    line = " | ".join(texts)

    return f"| {line} |"


def markdown_table(columns: list[str], rows: list[list]) -> str:
    """Markdown-таблица из названий столбцов и строк."""
    separator = "|" + "---|" * len(columns)
    lines = [markdown_line(columns), separator]
    lines += [markdown_line(cells) for cells in rows]

    table = "\n".join(lines)
    return table


def format_table(summary: list[dict]) -> str:
    """Markdown-таблица по результату summarize."""
    columns = ["датасет", "вариант", "эпоха", "точность, %", "запусков", "устройство"]
    rows = []
    for item in summary:
        score = format_score(item)
        cells = [item["dataset"], item["variant"], item["epoch"], score, item["runs"], item["devices"]]
        rows.append(cells)

    table = markdown_table(columns, rows)
    return table

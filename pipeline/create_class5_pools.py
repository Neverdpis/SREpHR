import csv
from pathlib import Path


def main():
    csv_path = Path("outputs/train_group_analysis/train_predictions_grouped.csv")
    out_dir = Path("outputs/train_group_analysis/pools")
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        "all": [],
        "CH": [],
        "CL": [],
        "IH": [],
        "IL": [],
    }

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["true_label"]) != 5:
                continue

            path = row["path"]
            groups["all"].append(path)

            g = row["group"]
            if g in groups:
                groups[g].append(path)

    for name, paths in groups.items():
        with open(out_dir / f"class5_{name}.txt", "w", encoding="utf-8") as f:
            for p in paths:
                f.write(p + "\n")

    for name, paths in groups.items():
        print(name, len(paths))

    print(f"Saved pool files to: {out_dir}")


if __name__ == "__main__":
    main()

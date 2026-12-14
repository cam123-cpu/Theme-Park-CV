"""Print dataset counts (markdown) for docs/TRAINING_DATA.md.

.venv/Scripts/python training/data/stats.py
"""

from __future__ import annotations

from collections import Counter

from common import read_manifest


def table(title: str, rows: Counter, cols: list[str], row_order: list[str]) -> None:
    print(f"\n{title}\n")
    print("| | " + " | ".join(cols) + " | total |")
    print("|---" * (len(cols) + 2) + "|")
    for r in row_order:
        vals = [rows.get((r, c), 0) for c in cols]
        if sum(vals):
            print(f"| {r} | " + " | ".join(str(v) for v in vals) + f" | {sum(vals)} |")
    tot = [sum(rows.get((r, c), 0) for r in row_order) for c in cols]
    print("| **total** | " + " | ".join(str(v) for v in tot) + f" | {sum(tot)} |")


def main() -> None:
    for task in ("restraint", "phone"):
        recs = read_manifest(task)
        live = [r for r in recs if not r.get("excluded")]
        excl = Counter((r.get("excluded") or "").split(":")[0] for r in recs if r.get("excluded"))
        print(f"\n## {task}: {len(recs)} records, {len(live)} usable (not excluded); excluded: {dict(excl)}")
        labels = sorted({str(r.get("label")) for r in live})
        splits = ["train", "val", "test", "None"]
        table(
            f"{task} - label x split (usable crops)",
            Counter((str(r.get("label")), str(r.get("split"))) for r in live),
            splits,
            labels,
        )
        srcs = sorted({r["source"] for r in live})
        table(
            f"{task} - label x source",
            Counter((str(r.get("label")), r["source"]) for r in live),
            srcs,
            labels,
        )
        ls = sorted({str(r.get("label_source")) for r in live})
        table(
            f"{task} - label_source x split",
            Counter((str(r.get("label_source")), str(r.get("split"))) for r in live),
            splits,
            ls,
        )
        lic = Counter(r.get("license") for r in live)
        print(f"\n{task} licenses: " + ", ".join(f"{k}: {v}" for k, v in lic.most_common()))
        parents = Counter(r["source"] for r in {r["parent_image_id"]: r for r in live}.values())
        print(f"{task} distinct parent images/clips by source: {dict(parents)}")


if __name__ == "__main__":
    main()

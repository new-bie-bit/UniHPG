import os
import json
import argparse
from pathlib import Path


def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "ProteinGO_Real" / "protein_descriptions.json"


def load_jsonl(path: str) -> dict:
    data = {}
    if not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                p_id = obj.get("p_id")
                txt = obj.get("text", "")
                if p_id and str(txt).strip():
                    data[p_id] = str(txt).strip()
            except Exception:
                continue
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_file", type=str, default=str(DEFAULT_OUTPUT_FILE))
    ap.add_argument("--world_size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    ap.add_argument("--delete_parts", action="store_true")
    args = ap.parse_args()

    base, _ext = os.path.splitext(args.output_file)
    final_json_path = args.output_file

    merged = {}
    if os.path.exists(final_json_path):
        try:
            with open(final_json_path, "r", encoding="utf-8") as f:
                merged = json.load(f)
            merged = {k: str(v).strip() for k, v in merged.items() if str(v).strip()}
        except Exception:
            merged = {}

    for r in range(int(args.world_size)):
        part_path = f"{base}.part{r}.jsonl"
        merged.update(load_jsonl(part_path))

    tmp = final_json_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    os.replace(tmp, final_json_path)

    if args.delete_parts:
        for r in range(int(args.world_size)):
            part_path = f"{base}.part{r}.jsonl"
            if os.path.exists(part_path):
                os.remove(part_path)

    print(f"[merge_json_parts] merged={len(merged)} -> {final_json_path}")


if __name__ == "__main__":
    main()

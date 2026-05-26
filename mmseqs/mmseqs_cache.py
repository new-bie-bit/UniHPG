import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Optional, Sequence


def sha256_file(path: str, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def load_json(path: str, default: Optional[Any] = None) -> Any:
    if not path or not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def ensure_mmseqs(mmseqs_bin: str) -> str:
    if not mmseqs_bin:
        mmseqs_bin = "mmseqs"
    if shutil.which(mmseqs_bin) is None:
        raise RuntimeError(f"mmseqs2 not found: {mmseqs_bin}")
    return mmseqs_bin


def get_mmseqs_version(mmseqs_bin: str) -> str:
    try:
        out = subprocess.check_output([mmseqs_bin, "version"], stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def run_cmd(cmd: Sequence[str], env: Optional[Dict[str, str]] = None) -> None:
    merged_env = None
    if env:
        merged_env = dict(os.environ)
        merged_env.update(env)
    subprocess.run(list(cmd), check=True, env=merged_env)


def db_prefix_exists(db_prefix: str) -> bool:
    if not db_prefix:
        return False
    matches = glob(db_prefix + "*")
    return any(os.path.isfile(p) for p in matches)


@dataclass
class TargetDBSpec:
    fasta_path: str
    fasta_sha256: str
    db_prefix: str
    meta_path: str
    mmseqs_bin: str
    mmseqs_version: str


def make_target_db_spec(db_root: str, fasta_path: str, mmseqs_bin: str) -> TargetDBSpec:
    fasta_sha = sha256_file(fasta_path)
    db_dir = os.path.join(db_root, "db", f"target_{os.path.basename(fasta_path)}_{fasta_sha[:16]}")
    db_prefix = os.path.join(db_dir, "targetDB")
    meta_path = os.path.join(db_dir, "meta.json")
    mmseqs_bin = ensure_mmseqs(mmseqs_bin)
    return TargetDBSpec(
        fasta_path=fasta_path,
        fasta_sha256=fasta_sha,
        db_prefix=db_prefix,
        meta_path=meta_path,
        mmseqs_bin=mmseqs_bin,
        mmseqs_version=get_mmseqs_version(mmseqs_bin),
    )


def make_query_db_prefix(work_dir: str) -> str:
    return os.path.join(work_dir, "queryDB")


def make_result_db_prefix(work_dir: str) -> str:
    return os.path.join(work_dir, "resultDB")


def make_tmp_dir(work_dir: str) -> str:
    return os.path.join(work_dir, "tmp")


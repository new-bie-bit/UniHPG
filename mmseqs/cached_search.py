import argparse
import hashlib
import os
import shutil
from glob import glob
from typing import Any, Dict, Optional

from .build_db import ensure_target_db
from .mmseqs_cache import (
    make_query_db_prefix,
    make_result_db_prefix,
    make_tmp_dir,
    run_cmd,
    save_json,
    sha256_file,
    stable_json_dumps,
)


def cached_search_to_tsv(
    *,
    db_root: str,
    target_fasta: str,
    query_fasta: str,
    mmseqs_bin: str = "mmseqs",
    threads: int = 8,
    search_params: Optional[Dict[str, Any]] = None,
    mmseqs_verbose: Optional[int] = None,
    format_output: str = "query,target,bits,evalue,fident",
    out_tsv: Optional[str] = None,
    force: bool = False,
) -> str:
    if not db_root:
        raise ValueError("db_root is required")
    if not os.path.exists(query_fasta):
        raise FileNotFoundError(query_fasta)
    if not os.path.exists(target_fasta):
        raise FileNotFoundError(target_fasta)

    target_spec = ensure_target_db(
        db_root=db_root,
        fasta_path=target_fasta,
        mmseqs_bin=mmseqs_bin,
        force=False,
        mmseqs_verbose=mmseqs_verbose,
    )
    query_sha = sha256_file(query_fasta)[:16]
    params = search_params or {}
    key_obj = {
        "query_sha256_16": query_sha,
        "target_sha256_16": target_spec.fasta_sha256[:16],
        "format_output": format_output,
        "threads": int(threads),
        "params": params,
    }
    key = hashlib.sha256(stable_json_dumps(key_obj).encode("utf-8")).hexdigest()[:16]

    work_dir = os.path.join(db_root, "cache", f"run_{key}")
    os.makedirs(work_dir, exist_ok=True)
    meta_path = os.path.join(work_dir, "meta.json")
    default_out = os.path.join(work_dir, "hits.tsv")
    out_tsv = out_tsv or default_out
    if (not force) and os.path.exists(out_tsv) and os.path.exists(meta_path):
        return out_tsv
    query_db_pref = make_query_db_prefix(work_dir)
    result_db_pref = make_result_db_prefix(work_dir)
    if (not force) and (not os.path.exists(out_tsv)):
        has_stale = bool(glob(query_db_pref + "*") or glob(result_db_pref + "*"))
        if os.path.exists(meta_path) or has_stale:
            force = True

    if force:
        for p in [out_tsv, meta_path]:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        for pref in [query_db_pref, result_db_pref]:
            try:
                for fp in glob(pref + "*"):
                    if os.path.isdir(fp):
                        shutil.rmtree(fp, ignore_errors=True)
                    elif os.path.exists(fp):
                        os.remove(fp)
            except Exception:
                pass
        try:
            td = make_tmp_dir(work_dir)
            if os.path.exists(td):
                shutil.rmtree(td, ignore_errors=True)
        except Exception:
            pass

    query_db = query_db_pref
    result_db = result_db_pref
    tmp_dir = make_tmp_dir(work_dir)
    os.makedirs(tmp_dir, exist_ok=True)

    createdb_cmd = [target_spec.mmseqs_bin, "createdb", query_fasta, query_db]
    if mmseqs_verbose is not None:
        createdb_cmd.extend(["-v", str(int(mmseqs_verbose))])
    run_cmd(createdb_cmd)

    search_cmd = [target_spec.mmseqs_bin, "search", query_db, target_spec.db_prefix, result_db, tmp_dir, "--threads", str(int(threads))]
    for k, v in (params or {}).items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                search_cmd.append(str(k))
            continue
        search_cmd.extend([str(k), str(v)])
    if mmseqs_verbose is not None and ("-v" not in params) and ("--verbosity" not in params):
        search_cmd.extend(["-v", str(int(mmseqs_verbose))])
    run_cmd(search_cmd)

    convert_cmd = [
        target_spec.mmseqs_bin,
        "convertalis",
        query_db,
        target_spec.db_prefix,
        result_db,
        out_tsv,
        "--format-output",
        format_output,
    ]
    if mmseqs_verbose is not None:
        convert_cmd.extend(["-v", str(int(mmseqs_verbose))])
    run_cmd(convert_cmd)

    save_json(
        meta_path,
        {
            "key": key_obj,
            "target_db": {
                "fasta_path": target_spec.fasta_path,
                "fasta_sha256": target_spec.fasta_sha256,
                "db_prefix": target_spec.db_prefix,
            },
            "query_fasta": query_fasta,
            "out_tsv": out_tsv,
            "createdb_query_cmd": createdb_cmd,
            "search_cmd": search_cmd,
            "convertalis_cmd": convert_cmd,
        },
    )
    return out_tsv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db_root", required=True, type=str)
    p.add_argument("--target_fasta", required=True, type=str)
    p.add_argument("--query_fasta", required=True, type=str)
    p.add_argument("--mmseqs_bin", default="mmseqs", type=str)
    p.add_argument("--threads", default=8, type=int)
    p.add_argument("--out_tsv", default="", type=str)
    p.add_argument("--force", action="store_true")
    p.add_argument("--format_output", default="query,target,bits,evalue,fident", type=str)
    p.add_argument("--min_seq_id", default=None, type=float)
    p.add_argument("--sensitivity", default=None, type=float)
    p.add_argument("--max_seqs", default=None, type=int)
    p.add_argument("--evalue", default=None, type=float)
    args = p.parse_args()

    params: Dict[str, Any] = {}
    if args.min_seq_id is not None:
        params["--min-seq-id"] = args.min_seq_id
    if args.sensitivity is not None:
        params["-s"] = args.sensitivity
    if args.max_seqs is not None:
        params["--max-seqs"] = args.max_seqs
    if args.evalue is not None:
        params["-e"] = args.evalue

    out = cached_search_to_tsv(
        db_root=args.db_root,
        target_fasta=args.target_fasta,
        query_fasta=args.query_fasta,
        mmseqs_bin=args.mmseqs_bin,
        threads=int(args.threads),
        search_params=params,
        format_output=args.format_output,
        out_tsv=(args.out_tsv or None),
        force=bool(args.force),
    )
    print(out)


if __name__ == "__main__":
    main()

import argparse
import os
from typing import Dict, Optional

from .mmseqs_cache import TargetDBSpec, db_prefix_exists, make_target_db_spec, run_cmd, load_json, save_json


def ensure_target_db(
    db_root: str,
    fasta_path: str,
    mmseqs_bin: str,
    force: bool = False,
    mmseqs_verbose: Optional[int] = None,
) -> TargetDBSpec:
    spec = make_target_db_spec(db_root=db_root, fasta_path=fasta_path, mmseqs_bin=mmseqs_bin)
    os.makedirs(os.path.dirname(spec.db_prefix), exist_ok=True)

    meta: Dict = load_json(spec.meta_path, default={})
    ok_meta = (
        meta.get("fasta_sha256") == spec.fasta_sha256
        and meta.get("fasta_path") == spec.fasta_path
        and meta.get("mmseqs_bin") == spec.mmseqs_bin
    )
    if (not force) and ok_meta and db_prefix_exists(spec.db_prefix):
        return spec

    cmd = [spec.mmseqs_bin, "createdb", spec.fasta_path, spec.db_prefix]
    if mmseqs_verbose is not None:
        cmd.extend(["-v", str(int(mmseqs_verbose))])
    run_cmd(cmd)
    save_json(
        spec.meta_path,
        {
            "fasta_path": spec.fasta_path,
            "fasta_sha256": spec.fasta_sha256,
            "mmseqs_bin": spec.mmseqs_bin,
            "mmseqs_version": spec.mmseqs_version,
            "createdb_cmd": cmd,
        },
    )
    return spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db_root", required=True, type=str)
    p.add_argument("--target_fasta", required=True, type=str)
    p.add_argument("--mmseqs_bin", default="mmseqs", type=str)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    ensure_target_db(
        db_root=args.db_root,
        fasta_path=args.target_fasta,
        mmseqs_bin=args.mmseqs_bin,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()

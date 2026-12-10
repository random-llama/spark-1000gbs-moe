#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""Clean-room auditor, SHA-256 manifest builder, Zenodo draft DOI reserver, and gated multi-platform publisher.

Usage:
  python tools/publish_all.py --audit                 # Clean-room binary/IP/secret audit across all 3 staged repos
  python tools/publish_all.py --manifest              # Rebuild deterministic SHA256SUMS.txt across all 3 repos
  python tools/publish_all.py --reserve-zenodo        # Create REVERSIBLE Zenodo draft deposition & print prereserved DOI
  python tools/publish_all.py --publish --yes-live    # Push GitHub x2 + HF + publish Zenodo DOI (IRREVERSIBLE!)
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request
import zipfile

CORE_DIR = pathlib.Path(__file__).resolve().parent.parent
RELEASE_ROOT = CORE_DIR.parent
RECIPE_DIR = RELEASE_ROOT / "dgx-spark-dsv41-1000gbs-recipe"
HF_DIR = RELEASE_ROOT / "hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2"
REPOS = [CORE_DIR, RECIPE_DIR, HF_DIR]

FORBIDDEN_EXTS = {".cubin", ".fatbin", ".so", ".o", ".a", ".dll", ".exe", ".bin", ".safetensors", ".gguf", ".pt"}
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB clean-room cap

SECRET_PATTERNS = [
    ("tailscale_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("ts_net", re.compile(r"\.ts\.net\b", re.I)),
    ("private_10_10", re.compile(r"\b10\.10\.10\.\d{1,3}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("gh_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def iter_repo_files(repo: pathlib.Path):
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(repo).parts
        if ".git" in rel_parts or "__pycache__" in rel_parts or ".work" in rel_parts:
            continue
        yield p


def run_audit() -> list[str]:
    issues = []
    scanned = 0
    for repo in REPOS:
        if not repo.exists():
            issues.append(f"MISSING repo dir: {repo}")
            continue
        for f in iter_repo_files(repo):
            scanned += 1
            rel = f.relative_to(RELEASE_ROOT).as_posix()
            if f.suffix.lower() in FORBIDDEN_EXTS:
                issues.append(f"FORBIDDEN_BINARY: {rel}")
            size = f.stat().st_size
            if size > MAX_FILE_BYTES:
                issues.append(f"OVERSIZED ({size:,} B > 5 MiB): {rel}")
            if f.suffix.lower() in {".pdf", ".png", ".gz", ".rbz", ".ots", ".zip"}:
                continue
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                issues.append(f"READ_ERR {rel}: {exc}")
                continue
            for label, rx in SECRET_PATTERNS:
                if rx.search(text):
                    # Allow this auditor's own regex definitions
                    if f.resolve() == pathlib.Path(__file__).resolve():
                        continue
                    issues.append(f"LEAK({label}): {rel}")
    print(f"CLEAN_ROOM_SCAN: {scanned} files across {len(REPOS)} repos -> {len(issues)} issue(s).")
    for i in issues:
        print("  !", i)
    return issues


def build_manifest() -> pathlib.Path:
    out = CORE_DIR / "SHA256SUMS.txt"
    lines = []
    for repo in REPOS:
        for f in iter_repo_files(repo):
            if f.resolve() == out.resolve() or f.suffix.lower() == ".ots":
                continue
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            rel = f.relative_to(RELEASE_ROOT).as_posix()
            lines.append(f"{digest}  {rel}")
    lines.sort(key=lambda ln: ln.split("  ", 1)[1])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    root_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"Wrote {out} ({len(lines)} files), root SHA-256 = {root_sha}")
    return out


def reserve_zenodo(token: str) -> dict:
    req = urllib.request.Request(
        "https://zenodo.org/api/deposit/depositions",
        data=b"{}",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dep_id = data["id"]
    doi = data["metadata"]["prereserve_doi"]["doi"]
    print(f"ZENODO_DRAFT_RESERVED: deposition_id={dep_id} doi={doi} (NOT published yet)")
    return {"deposition_id": dep_id, "doi": doi, "bucket": data.get("links", {}).get("bucket")}


def zip_repo(repo: pathlib.Path, out_zip: pathlib.Path) -> pathlib.Path:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in iter_repo_files(repo):
            if f.suffix.lower() == ".zip":
                continue
            zf.write(f, arcname=f"{repo.name}/{f.relative_to(repo).as_posix()}")
    return out_zip


def publish_live(args) -> int:
    issues = run_audit()
    if issues:
        sys.exit("REFUSED: Clean-room audit failed; fix issues before live publishing.")
    if not args.yes_live:
        sys.exit("REFUSED: Pass --yes-live after human review to execute irreversible live publishing.")

    gh_owner = args.github_owner
    hf_repo = args.hf_repo
    core_slug = f"{gh_owner}/spark-1000gbs-moe"
    recipe_slug = f"{gh_owner}/dgx-spark-dsv41-1000gbs-recipe"

    for repo_dir, slug, desc in (
        (CORE_DIR, core_slug, "Breaking the LPDDR5x Memory Wall on 552B Sparse MoEs (Dual DGX Spark TP=2)"),
        (RECIPE_DIR, recipe_slug, "Turnkey 2x NVIDIA DGX Spark Playbook for DeepSeek-V4.1-Flash (EAQ-2.16 + HotBP + Coal4)"),
    ):
        subprocess.run(["gh", "repo", "create", slug, "--public", "--description", desc, "--source", str(repo_dir), "--remote", "origin", "--push"], check=False)
        subprocess.run(["git", "-C", str(repo_dir), "push", "origin", "main", "--tags"], check=True)

    # Create GitHub v1.0.0 releases
    core_assets = [
        str(CORE_DIR / "paper" / "main.pdf"),
        str(CORE_DIR / "SHA256SUMS.txt"),
        str(CORE_DIR / "benchmarks" / "receipts" / "phase17_scorecard_tp2.json"),
    ]
    for opt in (
        CORE_DIR / "SHA256SUMS.txt.ots",
        CORE_DIR / "paper" / "main.pdf.ots",
        *sorted((CORE_DIR / "benchmarks" / "receipts").glob("receiptbench-*.rbz")),
    ):
        if opt.exists():
            core_assets.append(str(opt))

    subprocess.run([
        "gh", "release", "create", "v1.0.0",
        "--repo", core_slug,
        "--title", "v1.0.0 — Breaking the LPDDR5x Memory Wall on 552B Sparse MoEs",
        "--notes-file", str(CORE_DIR / "RELEASE_NOTES_v1.0.0.md"),
        *core_assets,
    ], check=True)

    subprocess.run([
        "gh", "release", "create", "v1.0.0",
        "--repo", recipe_slug,
        "--title", "v1.0.0 — Turnkey 2x DGX Spark Deployment Playbook",
        "--notes", f"Turnkey 2x NVIDIA DGX Spark deployment playbook. Companion paper & kernels: https://github.com/{core_slug} | Calibration artifacts: https://huggingface.co/{hf_repo}",
    ], check=True)

    # Upload Hugging Face artifact repo
    from huggingface_hub import HfApi  # type: ignore
    api = HfApi()
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(HF_DIR), repo_id=hf_repo, repo_type="model", ignore_patterns=[".git/*", ".git/**"])
    print(f"Uploaded Hugging Face repo: https://huggingface.co/{hf_repo}")

    # Publish Zenodo if deposition_id + token supplied
    if args.zenodo_deposition_id and os.environ.get("ZENODO_TOKEN"):
        token = os.environ["ZENODO_TOKEN"]
        dep_id = args.zenodo_deposition_id
        meta = json.loads((CORE_DIR / ".zenodo.json").read_text(encoding="utf-8"))
        # Upload files via bucket API (PUT raw bytes, no JSON content-type conflict)
        req_get = urllib.request.Request(
            f"https://zenodo.org/api/deposit/depositions/{dep_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req_get, timeout=30) as resp:
            dep = json.loads(resp.read().decode("utf-8"))
        bucket = dep["links"]["bucket"]
        tmp_core_zip = RELEASE_ROOT / "spark-1000gbs-moe-v1.0.0.zip"
        tmp_recipe_zip = RELEASE_ROOT / "dgx-spark-dsv41-1000gbs-recipe-v1.0.0.zip"
        zip_repo(CORE_DIR, tmp_core_zip)
        zip_repo(RECIPE_DIR, tmp_recipe_zip)
        try:
            upload_list = [
                ("main.pdf", CORE_DIR / "paper" / "main.pdf"),
                (tmp_core_zip.name, tmp_core_zip),
                (tmp_recipe_zip.name, tmp_recipe_zip),
                ("SHA256SUMS.txt", CORE_DIR / "SHA256SUMS.txt"),
            ]
            for ots_name, ots_path in (("SHA256SUMS.txt.ots", CORE_DIR / "SHA256SUMS.txt.ots"), ("main.pdf.ots", CORE_DIR / "paper" / "main.pdf.ots")):
                if ots_path.exists():
                    upload_list.append((ots_name, ots_path))
            for rbz in sorted((CORE_DIR / "benchmarks" / "receipts").glob("receiptbench-*.rbz")):
                upload_list.append((rbz.name, rbz))
            for fname, fpath in upload_list:
                put_req = urllib.request.Request(
                    f"{bucket}/{fname}",
                    data=fpath.read_bytes(),
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
                    method="PUT",
                )
                with urllib.request.urlopen(put_req, timeout=120) as r:
                    r.read()
                print(f"Uploaded to Zenodo bucket: {fname}")
        finally:
            tmp_core_zip.unlink(missing_ok=True)
            tmp_recipe_zip.unlink(missing_ok=True)

        put_meta = urllib.request.Request(
            f"https://zenodo.org/api/deposit/depositions/{dep_id}",
            data=json.dumps({"metadata": meta}).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(put_meta, timeout=30) as r:
            r.read()

        pub_req = urllib.request.Request(
            f"https://zenodo.org/api/deposit/depositions/{dep_id}/actions/publish",
            data=b"",
            headers={"Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urllib.request.urlopen(pub_req, timeout=30) as r:
            pub = json.loads(r.read().decode("utf-8"))
        print(f"PUBLISHED ZENODO DOI: https://doi.org/{pub.get('doi')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--reserve-zenodo", action="store_true")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--yes-live", action="store_true")
    ap.add_argument("--github-owner", default="random-llama")
    ap.add_argument("--hf-repo", default="randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2")
    ap.add_argument("--zenodo-deposition-id", default="")
    args = ap.parse_args()

    if args.audit:
        return 1 if run_audit() else 0
    if args.manifest:
        build_manifest()
        return 0
    if args.reserve_zenodo:
        tok = os.environ.get("ZENODO_TOKEN", "").strip()
        if not tok:
            sys.exit("ERROR: Set ZENODO_TOKEN in environment first.")
        reserve_zenodo(tok)
        return 0
    if args.publish:
        return publish_live(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

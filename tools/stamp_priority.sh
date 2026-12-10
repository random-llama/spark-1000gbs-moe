#!/usr/bin/env bash
# stamp_priority.sh — Recompute SHA256SUMS.txt, GPG-sign commit/tag/manifest,
# and anchor cryptographic priority proofs via OpenTimestamps (ots).
#
# Usage:
#   bash tools/stamp_priority.sh [v1.0.0] [GPG_KEY_ID]
set -euo pipefail

TAG="${1:-v1.0.0}"
GPG_KEY="${2:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RELEASE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
HF_REPO="${RELEASE_ROOT}/hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2"

cd "${RELEASE_ROOT}"
echo "[1/4] Computing deterministic SHA256SUMS.txt across both release repositories..."
python3 - <<'PY'
import hashlib, os
from pathlib import Path

root = Path(".").resolve()
targets = [
    root / "spark-1000gbs-moe",
    root / "hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2",
]
entries = []
for base in targets:
    if not base.exists():
        continue
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if "/.git/" in f"/{rel}/" or rel.endswith(("SHA256SUMS.txt", "SHA256SUMS.txt.asc", "SHA256SUMS.txt.ots")):
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        entries.append((rel, h))

entries.sort(key=lambda x: x[0])
out = root / "spark-1000gbs-moe" / "SHA256SUMS.txt"
out.write_text("\n".join(f"{h}  {rel}" for rel, h in entries) + "\n", encoding="utf-8")
manifest_sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"Wrote {len(entries)} entries to {out}")
print(f"ROOT_SHA256(SHA256SUMS.txt) = {manifest_sha}")
PY

cd "${REPO_ROOT}"
echo "[2/4] Signing SHA256SUMS.txt with GPG (if available)..."
if command -v gpg >/dev/null 2>&1; then
  GPG_ARGS=(--armor --detach-sign --output SHA256SUMS.txt.asc)
  if [ -n "${GPG_KEY}" ]; then
    GPG_ARGS+=(--local-user "${GPG_KEY}")
  fi
  gpg "${GPG_ARGS[@]}" SHA256SUMS.txt
  echo "Created SHA256SUMS.txt.asc"
else
  echo "SKIP: gpg not installed. Install GnuPG and re-run to create SHA256SUMS.txt.asc."
fi

echo "[3/4] Creating GPG-signed git tag ${TAG}..."
if command -v gpg >/dev/null 2>&1; then
  git add SHA256SUMS.txt
  git commit -m "chore(release): update SHA256SUMS.txt for ${TAG}" || true
  if [ -n "${GPG_KEY}" ]; then
    git tag -u "${GPG_KEY}" -m "Release ${TAG}: spark-1000gbs-moe" "${TAG}"
  else
    git tag -s -m "Release ${TAG}: spark-1000gbs-moe" "${TAG}"
  fi
  echo "Created signed tag ${TAG}"
else
  echo "SKIP: gpg not installed; run 'git tag -s ${TAG}' once GPG is configured."
fi

echo "[4/4] Anchoring SHA256SUMS.txt and paper/main.pdf via OpenTimestamps (ots)..."
if command -v ots >/dev/null 2>&1; then
  ots stamp SHA256SUMS.txt
  if [ -f paper/main.pdf ]; then
    ots stamp paper/main.pdf
  fi
  echo "Created OpenTimestamps proofs (.ots). Run 'ots upgrade' after ~1 hour for full Bitcoin block attestation."
else
  echo "SKIP: opentimestamps-client ('ots') not installed. Install via 'pip install opentimestamps-client' and run:"
  echo "  ots stamp SHA256SUMS.txt paper/main.pdf"
fi

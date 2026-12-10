# Priority, Timestamping & Publication Checklist

Do **not** push either staged repository to GitHub or Hugging Face until you
complete Steps 1 through 4 in order. Both repositories under
`d:\beastllama-lab\release\` are initialized locally on `main` with zero
configured remotes.

## Pre-Release Priority Sequence

1. **Optional Provisional Patent Review (Before Any Public Disclosure)**
   - Review the six core technical primitives documented in `paper/main.pdf` and
     `docs/ARCHITECTURE_DEEP_DIVE.md`:
     1. Energy-Weighted Asymmetric Quantization (`EAQ-2.16`) + Hot-64 Dual-Plane
        Speculation (`HotBP=1..3`) with zero-overhead SASS dispatch.
     2. Two-Pass Free-Ride Coalesced Top-K (`Coal2..4`) with unscaled
        orthogonal router projection (`a = 1.0`) and `L37..39` MTP tap protection.
     3. Zero-Sync Single-Graph Mid-Pass Speculative Pruning (`IG-DREM L15` via
        native `pick = -1, wts = 0.0f` dead-row masking).
     4. Roofline-Split Dual-Format Dispatch (`FP8` prefill shadow for `M >= 128`,
        `3b/4b EXL3` decode for `M < 128`).
     5. Margin-Exact Dual-Precision Target Head Fast-Path (`HeadK4` -> `Head6b`
        fallback inequality and `2 * Delta_max` exactness bound).
   - Under 35 U.S.C. 102(b)(1), US inventors have a 12-month grace period after
     public disclosure, whereas most foreign jurisdictions require filing
     **before** public release.

2. **Populate ORCID in `CITATION.cff`**
   - Create or confirm your ORCID iD at https://orcid.org.
   - Replace the commented `orcid:` line in both:
     - `spark-1000gbs-moe/CITATION.cff`
     - `hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2/CITATION.cff`

3. **Cryptographic Signing & Bitcoin OpenTimestamps (`.ots`)**
   - Run `bash tools/stamp_priority.sh` inside `spark-1000gbs-moe/`:
     - Regenerates deterministic `SHA256SUMS.txt` covering both repos.
     - Creates a GPG-signed annotated tag `v1.0.0` (`git tag -s v1.0.0`).
     - Creates detached GPG signature `SHA256SUMS.txt.asc`.
     - Stamps `SHA256SUMS.txt` and `paper/main.pdf` onto the Bitcoin
       blockchain via `ots stamp` (`SHA256SUMS.txt.ots`, `paper/main.pdf.ots`).
   - Archive `SHA256SUMS.txt`, `.asc`, and `.ots` proofs offline.

4. **Publish GitHub & Mint Archival Zenodo DOI**
   - Create public GitHub repo `randomllama/spark-1000gbs-moe`.
   - Enable Zenodo GitHub integration (`https://zenodo.org/account/settings/github/`).
   - Push `main` and signed tag `v1.0.0`:
     `git remote add origin git@github.com:randomllama/spark-1000gbs-moe.git`
     `git push -u origin main --tags`
   - Create GitHub Release `v1.0.0` attaching `paper/main.pdf`,
     `SHA256SUMS.txt`, `SHA256SUMS.txt.asc`, and `SHA256SUMS.txt.ots`.
   - Record the minted Zenodo DOI (`10.5281/zenodo.<ID>`) in `CITATION.cff` and
     `README.md`.

5. **Publish Hugging Face Companion Artifact Repo & Mint HF DOI**
   - Create HF model/artifact repo `randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2`.
   - Upload `hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2/` via `huggingface-cli upload`.
   - Mint the Hugging Face DOI from the repository Settings tab and update
     `CITATION.cff`.

6. **arXiv Submission & ReceiptBench Publication**
   - Upload `paper/` (`main.tex`, `references.bib`, `figures/*.pdf`) to arXiv
     (`cs.DC` primary, `cs.LG` and `cs.AR` cross-list).
   - Submit `benchmarks/receipts/receiptbench_v0.1_dgx_spark_tp2.json` to
     `receiptbench.dev`.

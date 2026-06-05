#!/usr/bin/env bash
set -euo pipefail

# Batch-download minimally preprocessed HCP diffusion files for a subject list.
# Default source: AWS Open Data mirror of HCP OpenAccess.
#
# Expected subject list file format:
#   one subject ID per line, e.g.:
#   100206
#   100307
#   # comments are allowed

usage() {
  cat <<'EOF'
Usage:
  bash scripts/download_hcp_100unrelated.sh \
    --subject-list data/hcp_subjects.txt \
    --out-dir data/hcp_1200 \
    [--bucket s3://hcp-openaccess/HCP_1200] \
    [--region us-east-1] \
    [--include-parcellation] \
    [--keep-paper-excluded] \
    [--anonymous] \
    [--no-requester-pays] \
    [--dry-run]

Required:
  --subject-list         Text file with one HCP subject ID per line.

Optional:
  --out-dir              Output root directory (default: data/hcp_1200)
  --bucket               S3 bucket prefix (default: s3://hcp-openaccess/HCP_1200)
  --region               AWS region for S3 requests (default: us-east-1)
  --include-parcellation Also try downloading wmparc/aparc+aseg for tissue-wise eval
  --keep-paper-excluded  Keep subjects excluded in the paper (default: excluded)
  --anonymous            Use anonymous access (--no-sign-request)
  --no-requester-pays    Disable --request-payer requester
  --dry-run              Print planned aws commands without executing

Notes:
  - Requires aws cli (aws --version).
  - If you see 403 Forbidden, configure AWS credentials from ConnectomeDB
    "Get/Reset AWS S3 Access" and run without --anonymous.
EOF
}

SUBJECT_LIST=""
OUT_DIR="data/hcp_1200"
BUCKET="s3://hcp-openaccess/HCP_1200"
REGION="us-east-1"
INCLUDE_PARC="0"
KEEP_PAPER_EXCLUDED="0"
ANONYMOUS="0"
REQUESTER_PAYS="1"
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject-list)
      SUBJECT_LIST="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --bucket)
      BUCKET="$2"
      shift 2
      ;;
    --region)
      REGION="$2"
      shift 2
      ;;
    --include-parcellation)
      INCLUDE_PARC="1"
      shift
      ;;
    --keep-paper-excluded)
      KEEP_PAPER_EXCLUDED="1"
      shift
      ;;
    --anonymous)
      ANONYMOUS="1"
      shift
      ;;
    --no-requester-pays)
      REQUESTER_PAYS="0"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$SUBJECT_LIST" ]]; then
  echo "Error: --subject-list is required." >&2
  usage
  exit 1
fi
if [[ ! -f "$SUBJECT_LIST" ]]; then
  echo "Error: subject list file not found: $SUBJECT_LIST" >&2
  exit 1
fi

if ! command -v aws >/dev/null 2>&1; then
  echo "Error: aws cli not found. Install AWS CLI first." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# Files needed for SH/CSD preparation from minimally preprocessed DWI.
DWI_FILES=(
  "T1w/Diffusion/data.nii.gz"
  "T1w/Diffusion/bvals"
  "T1w/Diffusion/bvecs"
  "T1w/Diffusion/nodif_brain_mask.nii.gz"
)

# Optional files for tissue-wise metrics (WM/GM/CSF) alignment.
PARC_FILES=(
  "T1w/wmparc.nii.gz"
  "T1w/aparc+aseg.nii.gz"
)

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] $*"
  else
    eval "$@"
  fi
}

aws_cp_cmd() {
  local src="$1"
  local dst="$2"
  local payer_flag=""
  if [[ "$REQUESTER_PAYS" == "1" ]]; then
    payer_flag="--request-payer requester"
  fi
  if [[ "$ANONYMOUS" == "1" ]]; then
    echo "aws s3 cp \"$src\" \"$dst\" --region \"$REGION\" $payer_flag --no-sign-request"
  else
    echo "aws s3 cp \"$src\" \"$dst\" --region \"$REGION\" $payer_flag"
  fi
}

count=0
skipped=0

# Paper excluded these IDs due to incomplete WM coverage.
PAPER_EXCLUDED=("101309" "108828" "131217" "131722" "189450")

is_paper_excluded() {
  local id="$1"
  for ex in "${PAPER_EXCLUDED[@]}"; do
    [[ "$id" == "$ex" ]] && return 0
  done
  return 1
}

# Support both newline-separated and comma-separated subject lists.
SUBJECTS_TMP="$(mktemp)"
tr ',' '\n' < "$SUBJECT_LIST" | sed 's/#.*$//' | xargs -n1 | sed '/^$/d' > "$SUBJECTS_TMP"

parsed_count="$(wc -l < "$SUBJECTS_TMP" | tr -d ' ')"
if [[ "$parsed_count" == "0" ]]; then
  rm -f "$SUBJECTS_TMP"
  echo "Error: no subject IDs parsed from $SUBJECT_LIST" >&2
  exit 1
fi

echo "Parsed subject IDs: $parsed_count"

while IFS= read -r sub; do
  if [[ "$KEEP_PAPER_EXCLUDED" == "0" ]] && is_paper_excluded "$sub"; then
    echo "[skip] paper-excluded subject: $sub"
    continue
  fi

  echo "\n==== Subject ${sub} ===="
  sub_out="${OUT_DIR}/${sub}"
  mkdir -p "$sub_out"

  for rel in "${DWI_FILES[@]}"; do
    src="${BUCKET}/${sub}/${rel}"
    dst_dir="${sub_out}/$(dirname "$rel")"
    mkdir -p "$dst_dir"
    dst="${dst_dir}/$(basename "$rel")"

    # Skip already downloaded files.
    if [[ -f "$dst" ]]; then
      echo "[skip] exists: $dst"
      skipped=$((skipped + 1))
      continue
    fi

    run_cmd "$(aws_cp_cmd "$src" "$dst")"
    count=$((count + 1))
  done

  if [[ "$INCLUDE_PARC" == "1" ]]; then
    for rel in "${PARC_FILES[@]}"; do
      src="${BUCKET}/${sub}/${rel}"
      dst_dir="${sub_out}/$(dirname "$rel")"
      mkdir -p "$dst_dir"
      dst="${dst_dir}/$(basename "$rel")"

      if [[ -f "$dst" ]]; then
        echo "[skip] exists: $dst"
        skipped=$((skipped + 1))
        continue
      fi

      # Parcellation location can vary; keep going on per-file failures.
      if [[ "$DRY_RUN" == "1" ]]; then
        echo "[dry-run] $(aws_cp_cmd "$src" "$dst")"
      else
        if [[ "$ANONYMOUS" == "1" ]]; then
          if aws s3 cp "$src" "$dst" --no-sign-request; then
            count=$((count + 1))
          else
            echo "[warn] not found or failed: $src"
          fi
        else
          if aws s3 cp "$src" "$dst"; then
            count=$((count + 1))
          else
            echo "[warn] not found or failed: $src"
          fi
        fi
      fi
    done
  fi
done < "$SUBJECTS_TMP"

rm -f "$SUBJECTS_TMP"

echo "\nDone."
echo "Downloaded commands/files attempted: $count"
echo "Skipped existing files: $skipped"
echo "Output directory: $OUT_DIR"

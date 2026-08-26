#!/usr/bin/env bash
# Rent one GPU instance, run the Tier-A profiling sweep unattended, upload the ProfileDB
# to S3, and self-terminate. Tries H100 first and falls back to L40S (see INSTANCE_TYPES).
#
# This is the script that produced validate/self_measured/. It is kept in the repo because
# the measurement is only reproducible if the harness is -- but it creates billable
# resources in whatever AWS account it is pointed at. Read it before running it.
#
# Design constraints, in the order they mattered:
#
#   No inbound access.  No key pair, no security-group rule, no SSH into a production
#   VPC. The instance is driven entirely by user-data and reports via S3.
#
#   Cannot outlive its budget.  Three independent stops: BudgetGuard inside the sweep,
#   a hard `shutdown` timer on the instance, and
#   instance-initiated-shutdown-behavior=terminate. Any one of them is sufficient.
#
#   Every created resource is recorded.  Each one appends to a manifest that
#   teardown.sh consumes, so cleanup does not depend on remembering what was made.
#
# Usage:
#   HF_SECRET_NAME=<secretsmanager name holding the HF token> ./launch.sh
set -euo pipefail

# No default: this script creates billable resources, so it must never guess which
# account to bill. Set AWS_PROFILE_NAME explicitly.
PROFILE="${AWS_PROFILE_NAME:?set AWS_PROFILE_NAME to the aws-cli profile to bill}"
# Regions to try, cheapest and largest pool first.
#
# The US regions are both cheaper and far bigger: p5.4xlarge is offered in 13 AZs across
# us-east-1 (6), us-west-2 (4) and us-east-2 (3) at $6.88/h, against 8 AZs in
# Asia/Europe at $8.26-$8.94. An earlier version of this script only tried the
# non-US regions -- that was simply a mistake, not a constraint. The assumed-role name
# carried a region hint that read like a hard boundary; it was not one. Check with a
# DryRun RunInstances before believing a naming convention: ours returned "would have
# succeeded" in us-east-1, where the on-demand P quota was 768 vCPUs against the 16 a
# p5.4xlarge needs.
#
# Sao Paulo stays out by default at $11.56/h: the run would cost $18.38 of a $20 budget.
REGIONS="${REGIONS:-us-east-1 us-west-2 us-east-2 ap-south-1 ap-northeast-1 eu-west-2}"
# The results bucket is created once and written cross-region, so it does not move when
# the instance does. Keeps one bucket per run regardless of how many regions we try.
BUCKET_REGION="${BUCKET_REGION:-eu-west-1}"
REGION="$BUCKET_REGION"   # used for bucket + pricing lookups until an instance region is picked
# Instance types to try, in preference order. H100 first because the whole point of the
# sweep is a self-measured cross-check against SpecDecode-Bench's published H100
# coefficients (CITATIONS.md `specdecode-bench`) -- that comparison only means anything on
# the same silicon.
#
# g6e (1x L40S 48GB) is the fallback, and it is a real result rather than a consolation
# prize: `l40s` is already in specsim's device list as datasheet-only, so a sweep there
# converts VALIDATION.md's "every non-H100 device is datasheet-only" into a measured
# entry. What it cannot do is validate the H100 efficiency factors, so the two outcomes
# are recorded differently.
#
# Every g6e size carries exactly one L40S; only vCPU and host RAM differ. They are
# therefore interchangeable for a single-GPU sweep, and listing several multiplies the
# capacity pool for an identical measurement. Ordered by how comfortably each runs vLLM's
# CPU-bound startup, not by price: g6e.xlarge's 4 vCPUs make model loading slow enough to
# eat budget, so it is the last resort despite being the cheapest.
INSTANCE_TYPES="${INSTANCE_TYPES:-p5.4xlarge g6e.2xlarge g6e.4xlarge g6e.xlarge}"
CEILING_USD="${CEILING_USD:-18.00}"    # hard ceiling; $2 of a $20 budget held back

# specsim's device name for each instance type. Wrong device = wrong datasheet peaks =
# meaningless efficiency factors, so this mapping is load-bearing, not cosmetic.
type_device() {
  case "$1" in
    p5.4xlarge)  echo h100_sxm ;;
    g6e.*)       echo l40s     ;;
    *)           echo ""       ;;      # refuse rather than guess
  esac
}

# On-demand rates vary by both type and region, so a single baked-in number would either
# overrun the ceiling in Sao Paulo or waste an hour of budget in Mumbai. Resolved once
# capacity is found, then passed to the hard cap and to BudgetGuard.
# Verified against the Pricing API on 2026-08-26.
rate_for() {
  case "$1:$2" in
    p5.4xlarge:us-*)        echo 6.880  ;;
    p5.4xlarge:ap-south-1)  echo 8.256  ;;
    p5.4xlarge:ap-northeast-1) echo 8.600 ;;
    p5.4xlarge:eu-west-2)   echo 8.944  ;;
    p5.4xlarge:sa-east-1)   echo 11.558 ;;
    g6e.xlarge:us-*)        echo 1.861  ;;
    g6e.2xlarge:us-*)       echo 2.242  ;;
    g6e.4xlarge:us-*)       echo 3.004  ;;
    *)                      echo ""     ;;   # unpriced: refuse, do not guess cheap
  esac
}
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
# Where the weights actually come from. meta-llama/* is gated behind *manual* approval,
# so a valid token is not sufficient -- the account must have been granted access, and a
# run that discovers this does so after paying for the vLLM install. The NousResearch
# mirror is architecture-identical, ungated, and carries all four safetensors shards;
# model/configs/PROVENANCE.md already sources specsim's vendored config from it for the
# same reason. --model stays the canonical id so the DB is labelled correctly.
HF_REPO="${HF_REPO:-NousResearch/Meta-Llama-3.1-8B-Instruct}"
HF_SECRET_NAME="${HF_SECRET_NAME:-}"
# Secrets Manager is region-scoped, and the secret need not live where the GPU does --
# on-demand p5.4xlarge is London-only in the EU, while the token sits in Ireland. The
# instance calls the eu-west-1 endpoint cross-region; only the ARN has to match.
HF_SECRET_REGION="${HF_SECRET_REGION:-eu-west-1}"
SPECSIM_REPO="${SPECSIM_REPO:-https://github.com/yashkgp/specsim.git}"

if [[ -z "$HF_SECRET_NAME" && "$HF_REPO" == meta-llama/* ]]; then
  echo "ERROR: $HF_REPO is gated and HF_SECRET_NAME is unset." >&2
  echo "Gating on meta-llama/* is manual-approval, so even a valid token fails unless" >&2
  echo "the account has been granted access. Either leave HF_REPO at its default" >&2
  echo "(the ungated NousResearch mirror) or supply a token for an approved account." >&2
  exit 2
fi

# Check the weights are reachable before renting anything. This is a public HEAD request
# from the laptop; the alternative is discovering a 401 on the instance after paying for
# an eight-gigabyte vLLM install, which is exactly what happened on run 4.
HF_CODE=$(curl -sL --max-time 25 -o /dev/null -w '%{http_code}' \
  "https://huggingface.co/${HF_REPO}/resolve/main/config.json" || echo 000)
if [[ -n "$HF_SECRET_NAME" ]]; then
  echo "weights    : $HF_REPO (token supplied; anonymous reachability = HTTP $HF_CODE)"
elif [[ "$HF_CODE" != "200" ]]; then
  echo "ERROR: $HF_REPO returns HTTP $HF_CODE anonymously and no token was given." >&2
  echo "Nothing has been created. Fix the repo id or supply HF_SECRET_NAME." >&2
  exit 2
else
  echo "weights    : $HF_REPO (ungated, HTTP 200, no token needed)"
fi

RUN_ID="$(date -u +%Y%m%d-%H%M%S)"
NAME="gpu-dev"
STACK="specsim-${RUN_ID}"
MANIFEST="$(cd "$(dirname "$0")" && pwd)/manifest-${RUN_ID}.env"
BUCKET="specsim-profile-${RUN_ID}"
ROLE="${STACK}-role"

aws() { command aws --profile "$PROFILE" --region "$REGION" --output text "$@"; }
record() { echo "$1=$2" >>"$MANIFEST"; echo "  created $1 = $2"; }

echo "run id     : $RUN_ID"
echo "manifest   : $MANIFEST"
echo "ceiling    : \$${CEILING_USD} (rate and hard cap resolved per region below)"
{
  echo "# specsim GPU sweep -- every resource below must be deleted by teardown.sh"
  echo "RUN_ID=$RUN_ID"
  echo "PROFILE=$PROFILE"
  echo "BUCKET_REGION=$BUCKET_REGION"
} >"$MANIFEST"

# --- results bucket -------------------------------------------------------------------
aws s3api create-bucket --bucket "$BUCKET" \
  --create-bucket-configuration "LocationConstraint=$BUCKET_REGION" >/dev/null
record BUCKET "$BUCKET"
aws s3api put-public-access-block --bucket "$BUCKET" \
  --public-access-block-configuration \
  "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true" >/dev/null

# --- source archive -------------------------------------------------------------------
# 'git archive HEAD' rather than the working tree: what runs on the GPU is then exactly a
# named commit, so a result can be traced back to the code that produced it. Uncommitted
# changes are deliberately excluded -- silently measuring un-recorded code would make the
# resulting ProfileDB unreproducible.
SRC_TGZ=$(mktemp -t specsim-src).tar.gz
( cd "$(dirname "$0")/../.." && git archive --format=tar.gz -o "$SRC_TGZ" HEAD )
SRC_COMMIT=$(cd "$(dirname "$0")/../.." && git rev-parse --short HEAD)
aws s3 cp "$SRC_TGZ" "s3://${BUCKET}/src/specsim.tar.gz" --region "$BUCKET_REGION" >/dev/null
rm -f "$SRC_TGZ"
echo "  source     : HEAD $SRC_COMMIT -> s3://${BUCKET}/src/specsim.tar.gz"
echo "SRC_COMMIT=$SRC_COMMIT" >>"$MANIFEST"

# --- instance role: write to exactly one prefix, read exactly one secret ---------------
TRUST='{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam create-role --role-name "$ROLE" --assume-role-policy-document "$TRUST" \
  --tags "Key=Project,Value=specsim" "Key=Name,Value=$NAME" >/dev/null
record ROLE "$ROLE"

SECRET_STMT=""
if [[ -n "$HF_SECRET_NAME" ]]; then
  SECRET_ARN=$(command aws --profile "$PROFILE" --region "$HF_SECRET_REGION" --output text \
    secretsmanager describe-secret --secret-id "$HF_SECRET_NAME" --query ARN)
  [[ -n "$SECRET_ARN" ]] || { echo "ERROR: secret $HF_SECRET_NAME not found in $HF_SECRET_REGION" >&2; exit 2; }
  echo "  secret     : $SECRET_ARN"
  echo "HF_SECRET=$HF_SECRET_NAME" >>"$MANIFEST"
  echo "HF_SECRET_REGION=$HF_SECRET_REGION" >>"$MANIFEST"
  SECRET_STMT=",{\"Effect\":\"Allow\",\"Action\":\"secretsmanager:GetSecretValue\",
    \"Resource\":\"${SECRET_ARN}\"}"
fi
aws iam put-role-policy --role-name "$ROLE" --policy-name inline \
  --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":[\"s3:PutObject\",\"s3:GetObject\"],
     \"Resource\":\"arn:aws:s3:::${BUCKET}/*\"}${SECRET_STMT}]}" >/dev/null
record ROLE_POLICY inline

aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
record INSTANCE_PROFILE "$ROLE"
aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
echo "  waiting 15s for IAM propagation"; sleep 15

# --- user data ------------------------------------------------------------------------
# A function, not a one-shot heredoc: it is re-rendered per candidate region so the S3
# region baked into it is always correct.
render_userdata() {
cat <<EOF
#!/bin/bash
exec > >(tee /var/log/specsim.log) 2>&1
set -x

# Hard cap, independent of anything the sweep does. Fires even if Python hangs.
( sleep $((HARD_CAP_MIN * 60)); shutdown -h now ) &

# Ship the log every 2 min so a failure is visible while it is still cheap to act on.
# There is deliberately no inbound access to this box, so without this the only report
# arrives after the run ends -- which is how a 90-second venv failure cost a full launch
# cycle to diagnose. Scrubbed on every upload, not just the final one, because a partial
# log is exactly as capable of carrying a credential as a complete one.
( while :; do
    sleep 120
    sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log \
      > /opt/progress.log 2>/dev/null
    aws s3 cp /opt/progress.log s3://${BUCKET}/progress.log --region $BUCKET_REGION \
      >/dev/null 2>&1 || true
  done ) &

# Lock clocks. Not an optimisation -- unlocked clocks drift, and drift invalidates the
# reported intervals rather than widening them (DECISIONS.md D-013).
MAXCLK=\$(nvidia-smi --query-gpu=clocks.max.graphics --format=csv,noheader,nounits | head -1)
nvidia-smi -pm 1 || true
nvidia-smi -lgc "\$MAXCLK" || echo "WARNING: could not lock clocks"

export HOME=/root
export HF_HOME=/opt/dlami/nvme/hf
mkdir -p "\$HF_HOME"

# Fetch the token with xtrace OFF and never put it in a variable or the environment.
#
# 'set -x' prints assignments *after* command substitution, so a plain
# HF_TOKEN=\$(aws secretsmanager get-secret-value ...) writes the literal token into
# /var/log/specsim.log -- which this script then uploads to S3. Writing straight to the
# token file huggingface_hub reads keeps it out of the log, out of the environment, and
# out of /proc/<pid>/environ.
if [ -n "$HF_SECRET_NAME" ]; then
  ( set +x
    umask 077
    mkdir -p "\$HF_HOME"
    # The console stores a "key/value" secret as a JSON object and a "plaintext" secret
    # as a bare string, and huggingface_hub only accepts the bare token. Writing the JSON
    # verbatim produces a non-empty file that fails authentication later with a 401 that
    # looks exactly like a permissions problem -- so normalise here rather than guess.
    aws secretsmanager get-secret-value --region $HF_SECRET_REGION \
      --secret-id "$HF_SECRET_NAME" --query SecretString --output text 2>/dev/null \
    | python3 -c 'import json,sys
raw = sys.stdin.read().strip()
tok = raw
if raw.startswith("{"):
    try:
        d = json.loads(raw)
        hits = [v for v in d.values() if isinstance(v, str) and v.startswith("hf_")]
        tok = hits[0] if hits else ""
    except ValueError:
        tok = ""
sys.stdout.write(tok)' > "\$HF_HOME/token"
  )
  chmod 600 "\$HF_HOME/token"
  if [ ! -s "\$HF_HOME/token" ]; then
    echo "ERROR: HF token fetch returned empty -- check the instance role can read"
    echo "       $HF_SECRET_NAME in $HF_SECRET_REGION. Aborting before wasting budget."
    # Scrub on this path too: bailing out is exactly when a traceback is most likely,
    # and an error-path upload bypassing the redaction was the original defect.
    sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log \
      > /opt/abort.log
    aws s3 cp /opt/abort.log s3://${BUCKET}/ --region $BUCKET_REGION || true
    shutdown -h now
  fi
fi

# The DLAMI base image ships python3.10 without ensurepip, so 'python3 -m venv' fails --
# and it fails *non-fatally*, leaving every later /opt/venv/bin/... call to die on "No
# such file or directory". Install the package and check the interpreter exists before
# relying on it.
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# ninja-build because FlashInfer JIT-compiles its attention kernels at engine start and
# shells out to ninja; without it vLLM dies after loading the model.
apt-get install -y -qq python3-venv python3-dev build-essential ninja-build
python3 -m venv /opt/venv
if [ ! -x /opt/venv/bin/python ]; then
  echo "ERROR: venv creation failed; nothing downstream can work. Aborting."
  sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log > /opt/abort.log
  aws s3 cp /opt/abort.log s3://${BUCKET}/ --region $BUCKET_REGION || true
  shutdown -h now
fi
/opt/venv/bin/pip install -q -U pip

# Cheap checks before expensive ones -- the same value-ordering rule the sweep's own
# stages follow. The first run of this script spent 55 minutes installing vLLM and then
# failed on a one-line interpreter check, because the order was the other way round.
PYVER=\$(/opt/venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
echo "python in venv: \$PYVER"

# Can this box actually fetch the weights? Run 4 installed vLLM and only then found the
# repo was gated. One request answers it.
HF_CODE=\$(curl -sL --max-time 30 -o /dev/null -w '%{http_code}' \
  "https://huggingface.co/${HF_REPO}/resolve/main/config.json")
echo "weights reachable: HTTP \$HF_CODE for ${HF_REPO}"
if [ "\$HF_CODE" != "200" ]; then
  echo "ERROR: cannot read ${HF_REPO} (HTTP \$HF_CODE). Aborting before the vLLM install."
  echo "       401/403 means gated: meta-llama/* needs manual approval on the account,"
  echo "       not merely a valid token. Use an ungated mirror instead."
  sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log > /opt/abort.log
  aws s3 cp /opt/abort.log s3://${BUCKET}/ --region $BUCKET_REGION || true
  shutdown -h now
fi

# Source arrives via S3, not git clone. The repo is private, the instance has no GitHub
# credentials, and it must not have any -- a deploy key or PAT on a throwaway box in a
# production account is a worse problem than the one it solves. launch.sh uploads a
# 'git archive' of HEAD, so what runs is exactly a recorded commit.
aws s3 cp s3://${BUCKET}/src/specsim.tar.gz /tmp/specsim.tar.gz --region $BUCKET_REGION
mkdir -p /opt/specsim && tar xzf /tmp/specsim.tar.gz -C /opt/specsim

# specsim itself installs in seconds (pyyaml and click), and installing it here rather
# than after vLLM is what makes a requires-python mismatch cost seconds instead of an
# hour of metered time.
if ! /opt/venv/bin/pip install -q -e /opt/specsim; then
  echo "ERROR: specsim failed to install under python \$PYVER."
  echo "       pyproject.toml requires >=3.11; this AMI must ship at least that."
  sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log > /opt/abort.log
  aws s3 cp /opt/abort.log s3://${BUCKET}/ --region $BUCKET_REGION || true
  shutdown -h now
fi
/opt/venv/bin/python -c 'import specsim; print("specsim import OK")'

# uv resolves and downloads in parallel; vLLM pulls torch plus the nvidia-* CUDA wheels,
# several GB in total, and on the 4-vCPU instance sizes that pip took roughly 55 minutes
# at \$1.86/h. This is the single most expensive line in the run.
/opt/venv/bin/pip install -q uv
/opt/venv/bin/uv pip install -q --python /opt/venv/bin/python "vllm==0.27.1" datasets
/opt/venv/bin/python -c 'import vllm; print("vllm", vllm.__version__)'

# Pin the attention backend rather than letting vLLM choose. For a measurement run an
# auto-selected backend is a problem in itself: FlashInfer and Triton kernels reach
# different fractions of peak, so the coefficients would depend on a choice nothing
# recorded. FlashInfer is the production default on Ada and Hopper, so prefer it -- but
# it JIT-compiles through ninja and nvcc, and the base image has neither by default.
# Whichever is used is written into the run row, so a DB always says what produced it.
if command -v ninja >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
  export VLLM_ATTENTION_BACKEND=FLASHINFER
else
  echo "nvcc or ninja missing (nvcc: \$(command -v nvcc || echo none)); FlashInfer cannot"
  echo "JIT its kernels, so pinning TRITON_ATTN, which needs no external toolchain."
  export VLLM_ATTENTION_BACKEND=TRITON_ATTN
fi
echo "attention backend: \$VLLM_ATTENTION_BACKEND"

/opt/venv/bin/python -m specsim.profile \
  --model "$MODEL" --hf-repo "$HF_REPO" --device $DEVICE \
  --notes "instance=$TRY_TYPE region=$TRY_REGION src=$SRC_COMMIT" \
  --db /opt/profile-${RUN_ID}.sqlite \
  --json-out /opt/profile-${RUN_ID}.json \
  --budget-usd $BUDGET_USD --hourly-usd $HOURLY_USD || echo "SWEEP FAILED"

# Scrub before upload. The token should never reach the log given the fetch above, but
# a stray 'hf_...' could still arrive via a library traceback or a vLLM debug line, and
# this log lands in S3. Defence in depth, because the cost of being wrong is a live
# credential in a bucket.
sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***REDACTED***/g' /var/log/specsim.log \
  > /opt/specsim-${RUN_ID}.log

aws s3 cp /opt/profile-${RUN_ID}.sqlite s3://${BUCKET}/ --region $BUCKET_REGION || true
aws s3 cp /opt/profile-${RUN_ID}.json   s3://${BUCKET}/ --region $BUCKET_REGION || true
aws s3 cp /opt/specsim-${RUN_ID}.log    s3://${BUCKET}/ --region $BUCKET_REGION || true
shutdown -h now
EOF
}

# --- launch: try each region, and every AZ within it ----------------------------------
# p5.4xlarge is scarce. On 2026-08-25 all 8 AZs that support it across Mumbai, Tokyo,
# London and Sao Paulo returned InsufficientInstanceCapacity simultaneously, and Capacity
# Blocks are unavailable on this account. WAIT_MIN>0 polls instead of giving up: nothing
# is billed while waiting, and the created IAM role and bucket cost nothing to hold.
WAIT_MIN="${WAIT_MIN:-0}"
POLL_SEC="${POLL_SEC:-300}"
DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
ATTEMPT=0

INSTANCE=""
INSTANCE_REGION=""
INSTANCE_TYPE=""
DEVICE=""
while :; do
ATTEMPT=$((ATTEMPT + 1))
[[ $WAIT_MIN -gt 0 ]] && echo "attempt $ATTEMPT ($(date -u +%H:%M:%SZ))"
# Type-major, not region-major: exhaust every region for the H100 before settling for the
# L40S. A region-major loop would take an L40S in us-east-1 while H100 capacity sat free
# in us-west-2, which inverts the whole point of the preference order.
for TRY_TYPE in $INSTANCE_TYPES; do
TRY_DEVICE=$(type_device "$TRY_TYPE")
if [[ -z "$TRY_DEVICE" ]]; then
  echo "no specsim device mapping for $TRY_TYPE -- skipping rather than guessing" >&2
  continue
fi
echo "=== $TRY_TYPE (specsim device: $TRY_DEVICE)"
for TRY_REGION in $REGIONS; do
  HOURLY_USD=$(rate_for "$TRY_TYPE" "$TRY_REGION")
  if [[ -z "$HOURLY_USD" ]]; then
    echo "region $TRY_REGION: no verified rate for $TRY_TYPE, skipping" ; continue
  fi
  echo "region $TRY_REGION"
  # Ubuntu 24.04, not 22.04: 22.04's system python is 3.10 and pyproject.toml requires
  # >=3.11, so specsim cannot install there at all. 24.04 ships python 3.12, and vLLM
  # 0.27.1 is an abi3 cp38 wheel declaring >=3.10,<3.15, so it is happy either way.
  AMI=$(command aws --profile "$PROFILE" --region "$TRY_REGION" --output text \
    ssm get-parameter --name \
    /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id \
    --query Parameter.Value 2>/dev/null)
  if [[ -z "$AMI" || "$AMI" == "None" ]]; then
    echo "  no DLAMI published in $TRY_REGION, skipping"; continue
  fi

  # Rate and cap are per (type, region), and user-data is regenerated so the rate, the
  # device name and the S3 region baked into it always match where this attempt is going.
  DEVICE="$TRY_DEVICE"
  HARD_CAP_MIN=$(awk -v c="$CEILING_USD" -v h="$HOURLY_USD" 'BEGIN{printf "%d", (c/h)*60}')
  BUDGET_USD=$(awk -v c="$CEILING_USD" 'BEGIN{printf "%.2f", c*0.85}')
  echo "  \$$HOURLY_USD/h -> hard cap ${HARD_CAP_MIN} min (\$$CEILING_USD), sweep guard \$$BUDGET_USD"
  USERDATA=$(mktemp)
  render_userdata >"$USERDATA"

  SUBNETS=$(command aws --profile "$PROFILE" --region "$TRY_REGION" --output text \
    ec2 describe-subnets --filters "Name=default-for-az,Values=true" \
    --query 'Subnets[].SubnetId')
  echo "  ami $AMI  subnets: $SUBNETS"

  for SUBNET in $SUBNETS; do
    set +e
    OUT=$(command aws --profile "$PROFILE" --region "$TRY_REGION" --output text \
      ec2 run-instances \
      --image-id "$AMI" --instance-type "$TRY_TYPE" --subnet-id "$SUBNET" \
      --iam-instance-profile "Name=$ROLE" \
      --instance-initiated-shutdown-behavior terminate \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=300,VolumeType=gp3,DeleteOnTermination=true}' \
      --user-data "file://$USERDATA" \
      --tag-specifications \
        "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=Project,Value=specsim},{Key=Owner,Value=yash},{Key=Stack,Value=$STACK},{Key=AutoTerminate,Value=true}]" \
      --query 'Instances[0].InstanceId' 2>&1)
    rc=$?
    set -e
    if [[ $rc -eq 0 && "$OUT" == i-* ]]; then
      INSTANCE="$OUT"; INSTANCE_REGION="$TRY_REGION"
      INSTANCE_TYPE="$TRY_TYPE"; DEVICE="$TRY_DEVICE"
      echo "  capacity found: $SUBNET"
      break
    fi
    if [[ "$OUT" == *InsufficientInstanceCapacity* ]]; then
      echo "  no capacity in $SUBNET"
    else
      # Collapse newlines rather than head -1: the useful line is often not the first,
      # and two Tokyo AZs previously reported a blank reason because of that.
      echo "  failed in $SUBNET: $(echo "$OUT" | tr '\n' ' ' | tr -s ' ' | cut -c1-200)" >&2
    fi
  done
  rm -f "$USERDATA"
  [[ -n "$INSTANCE" ]] && break
done
[[ -n "$INSTANCE" ]] && break
done
[[ -n "$INSTANCE" ]] && break
if [[ $WAIT_MIN -le 0 ]] || [[ $(date +%s) -ge $DEADLINE ]]; then break; fi
echo "  no capacity anywhere; sleeping ${POLL_SEC}s ($(( (DEADLINE - $(date +%s)) / 60 )) min left)"
sleep "$POLL_SEC"
done

if [[ -z "$INSTANCE" ]]; then
  echo >&2
  echo "ERROR: no capacity for any of [$INSTANCE_TYPES] in any AZ of: $REGIONS" >&2
  echo "Tear down what was created:  $(dirname "$0")/teardown.sh $MANIFEST" >&2
  echo "Nothing was billed -- no instance ever started." >&2
  echo "Retry with WAIT_MIN=180 to poll every 5 min for three hours." >&2
  exit 1
fi
record INSTANCE_REGION "$INSTANCE_REGION"
record INSTANCE_TYPE "$INSTANCE_TYPE"
record DEVICE "$DEVICE"
record HOURLY_USD "$HOURLY_USD"
record INSTANCE "$INSTANCE"
rm -f "$USERDATA"

echo
echo "launched $INSTANCE as '$NAME' -- $INSTANCE_TYPE in $INSTANCE_REGION"
echo "device   : $DEVICE at \$$HOURLY_USD/h"
if [[ "$DEVICE" != "h100_sxm" ]]; then
  echo "NOTE     : this is the fallback device. It gives self-measured coefficients for"
  echo "           '$DEVICE', which specsim currently has as datasheet-only -- but it"
  echo "           cannot cross-check the H100 efficiency factors, which is the primary"
  echo "           result. Record it as such in VALIDATION.md."
fi
echo "results  : s3://${BUCKET}/"
echo "watch    : aws --profile $PROFILE --region $INSTANCE_REGION ec2 describe-instances \\"
echo "             --instance-ids $INSTANCE --query 'Reservations[].Instances[].State.Name'"
echo
echo "WHEN DONE, RUN:  $(dirname "$0")/teardown.sh $MANIFEST"

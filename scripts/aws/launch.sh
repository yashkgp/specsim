#!/usr/bin/env bash
# Launch one p5.4xlarge (1x H100 80GB SXM) in eu-west-2, run the Tier-A sweep
# unattended, upload the ProfileDB to S3, and self-terminate.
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

PROFILE="${AWS_PROFILE_NAME:-prod}"
# Regions to try for the instance, cheapest first. p5.4xlarge on-demand exists only in
# London, Mumbai, Jakarta, Tokyo and Sao Paulo; London had no capacity in any AZ, and
# Capacity Blocks are unavailable on this account ("pending verification"), so the only
# lever left is to try elsewhere. Sao Paulo is omitted by default at $11.56/h -- the run
# would cost $18.38 of a $20 budget, leaving no margin.
REGIONS="${REGIONS:-ap-south-1 ap-northeast-1 eu-west-2}"
# The results bucket is created once and written cross-region, so it does not move when
# the instance does. Keeps one bucket per run regardless of how many regions we try.
BUCKET_REGION="${BUCKET_REGION:-eu-west-1}"
REGION="$BUCKET_REGION"   # used for bucket + pricing lookups until an instance region is picked
INSTANCE_TYPE="${INSTANCE_TYPE:-p5.4xlarge}"
CEILING_USD="${CEILING_USD:-18.00}"    # hard ceiling; $2 of a $20 budget held back
# On-demand p5.4xlarge is priced very differently by region, so a single baked-in rate
# would either overrun the ceiling in Sao Paulo or waste time in Mumbai. The rate is
# resolved once capacity is found and passed to both the hard cap and BudgetGuard.
region_hourly() {
  case "$1" in
    ap-south-1)     echo 8.256  ;;
    ap-northeast-1) echo 8.600  ;;
    eu-west-2)      echo 8.944  ;;
    sa-east-1)      echo 11.558 ;;
    *)              echo 12.000 ;;   # unknown region: assume dear, cap conservatively
  esac
}
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
HF_SECRET_NAME="${HF_SECRET_NAME:-}"
# Secrets Manager is region-scoped, and the secret need not live where the GPU does --
# on-demand p5.4xlarge is London-only in the EU, while the token sits in Ireland. The
# instance calls the eu-west-1 endpoint cross-region; only the ARN has to match.
HF_SECRET_REGION="${HF_SECRET_REGION:-eu-west-1}"
SPECSIM_REPO="${SPECSIM_REPO:-https://github.com/yashkgp/specsim.git}"

if [[ -z "$HF_SECRET_NAME" && "$MODEL" == meta-llama/* ]]; then
  echo "ERROR: $MODEL is a gated repo and HF_SECRET_NAME is unset." >&2
  echo "Put a Hugging Face token in Secrets Manager and pass its name, or set" >&2
  echo "MODEL to an ungated model (Qwen/Qwen3-8B). Launching without it would" >&2
  echo "burn the budget failing to download weights." >&2
  exit 2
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
    {\"Effect\":\"Allow\",\"Action\":[\"s3:PutObject\"],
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
    aws secretsmanager get-secret-value --region $HF_SECRET_REGION \
      --secret-id "$HF_SECRET_NAME" --query SecretString --output text \
      > "\$HF_HOME/token" 2>/dev/null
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

python3 -m venv /opt/venv
/opt/venv/bin/pip install -q -U pip
/opt/venv/bin/pip install -q "vllm==0.27.1" datasets
git clone --depth 1 $SPECSIM_REPO /opt/specsim
/opt/venv/bin/pip install -q -e /opt/specsim

/opt/venv/bin/python -m specsim.profile \
  --model "$MODEL" --device h100_sxm \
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
while :; do
ATTEMPT=$((ATTEMPT + 1))
[[ $WAIT_MIN -gt 0 ]] && echo "attempt $ATTEMPT ($(date -u +%H:%M:%SZ))"
for TRY_REGION in $REGIONS; do
  echo "region $TRY_REGION"
  AMI=$(command aws --profile "$PROFILE" --region "$TRY_REGION" --output text \
    ssm get-parameter --name \
    /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
    --query Parameter.Value 2>/dev/null)
  if [[ -z "$AMI" || "$AMI" == "None" ]]; then
    echo "  no DLAMI published in $TRY_REGION, skipping"; continue
  fi

  # Rate and cap are per-region, and user-data is regenerated so both land inside it.
  HOURLY_USD=$(region_hourly "$TRY_REGION")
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
      --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --subnet-id "$SUBNET" \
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
if [[ $WAIT_MIN -le 0 ]] || [[ $(date +%s) -ge $DEADLINE ]]; then break; fi
echo "  no capacity anywhere; sleeping ${POLL_SEC}s ($(( (DEADLINE - $(date +%s)) / 60 )) min left)"
sleep "$POLL_SEC"
done

if [[ -z "$INSTANCE" ]]; then
  echo >&2
  echo "ERROR: no $INSTANCE_TYPE capacity in any AZ of: $REGIONS" >&2
  echo "Tear down what was created:  $(dirname "$0")/teardown.sh $MANIFEST" >&2
  echo "Nothing was billed -- no instance ever started." >&2
  echo "Retry with WAIT_MIN=180 to poll every 5 min for three hours." >&2
  exit 1
fi
record INSTANCE_REGION "$INSTANCE_REGION"
record HOURLY_USD "$HOURLY_USD"
record INSTANCE "$INSTANCE"
rm -f "$USERDATA"

echo
echo "launched $INSTANCE as '$NAME'"
echo "results  : s3://${BUCKET}/"
echo "watch    : aws --profile $PROFILE --region $REGION ec2 describe-instances \\"
echo "             --instance-ids $INSTANCE --query 'Reservations[].Instances[].State.Name'"
echo
echo "WHEN DONE, RUN:  $(dirname "$0")/teardown.sh $MANIFEST"

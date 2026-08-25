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
REGION="${AWS_REGION_NAME:-eu-west-2}"
INSTANCE_TYPE="${INSTANCE_TYPE:-p5.4xlarge}"
HOURLY_USD="${HOURLY_USD:-8.944}"
BUDGET_USD="${BUDGET_USD:-15.00}"      # sweep's own guard; below the $20 ceiling
HARD_CAP_MIN="${HARD_CAP_MIN:-120}"    # 2.0 h => $17.89, still inside $20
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
echo "budget     : \$${BUDGET_USD} sweep guard, ${HARD_CAP_MIN} min hard cap"
{
  echo "# specsim GPU sweep -- every resource below must be deleted by teardown.sh"
  echo "RUN_ID=$RUN_ID"
  echo "PROFILE=$PROFILE"
  echo "REGION=$REGION"
} >"$MANIFEST"

# --- results bucket -------------------------------------------------------------------
aws s3api create-bucket --bucket "$BUCKET" \
  --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null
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
USERDATA=$(mktemp)
cat >"$USERDATA" <<EOF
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
    aws s3 cp /opt/abort.log s3://${BUCKET}/ --region $REGION || true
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

aws s3 cp /opt/profile-${RUN_ID}.sqlite s3://${BUCKET}/ --region $REGION || true
aws s3 cp /opt/profile-${RUN_ID}.json   s3://${BUCKET}/ --region $REGION || true
aws s3 cp /opt/specsim-${RUN_ID}.log    s3://${BUCKET}/ --region $REGION || true
shutdown -h now
EOF

# --- launch ---------------------------------------------------------------------------
AMI=$(aws ssm get-parameter --name \
  /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query Parameter.Value 2>/dev/null || echo "ami-02a22b9a64e7f5df8")
SUBNET=$(aws ec2 describe-subnets \
  --filters "Name=default-for-az,Values=true" \
  --query 'Subnets[0].SubnetId')

echo "  ami $AMI  subnet $SUBNET"
INSTANCE=$(aws ec2 run-instances \
  --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --subnet-id "$SUBNET" \
  --iam-instance-profile "Name=$ROLE" \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=300,VolumeType=gp3,DeleteOnTermination=true}' \
  --user-data "file://$USERDATA" \
  --tag-specifications \
    "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=Project,Value=specsim},{Key=Owner,Value=yash},{Key=Stack,Value=$STACK},{Key=AutoTerminate,Value=true}]" \
  --query 'Instances[0].InstanceId')
record INSTANCE "$INSTANCE"
rm -f "$USERDATA"

echo
echo "launched $INSTANCE as '$NAME'"
echo "results  : s3://${BUCKET}/"
echo "watch    : aws --profile $PROFILE --region $REGION ec2 describe-instances \\"
echo "             --instance-ids $INSTANCE --query 'Reservations[].Instances[].State.Name'"
echo
echo "WHEN DONE, RUN:  $(dirname "$0")/teardown.sh $MANIFEST"

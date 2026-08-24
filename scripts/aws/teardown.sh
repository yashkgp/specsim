#!/usr/bin/env bash
# Delete every resource launch.sh created, in dependency order, then prove it.
#
# Manifest-driven rather than tag-driven: a tag query can silently return nothing if a
# tag failed to apply, and "nothing found" then looks identical to "nothing left".
# Reading back the recorded ids means a resource that cannot be deleted is reported as a
# failure instead of being quietly skipped.
#
# Idempotent: safe to re-run, and it exits non-zero if anything survives.
#
# Usage:  ./teardown.sh scripts/aws/manifest-<run-id>.env
#         ./teardown.sh --all      # sweep every specsim manifest in this directory
set -uo pipefail

teardown_one() {
  local manifest="$1"
  [[ -f "$manifest" ]] || { echo "no such manifest: $manifest" >&2; return 1; }
  # shellcheck disable=SC1090
  source "$manifest"
  local profile="${PROFILE:-prod}" region="${REGION:-eu-west-2}"
  local failed=0
  echo "=== tearing down ${RUN_ID:-unknown} (profile=$profile region=$region)"

  aws() { command aws --profile "$profile" --region "$region" --output text "$@"; }

  # 1. instance first -- it holds the instance profile, so IAM deletion fails until the
  #    instance is gone.
  if [[ -n "${INSTANCE:-}" ]]; then
    local state
    state=$(aws ec2 describe-instances --instance-ids "$INSTANCE" \
      --query 'Reservations[].Instances[].State.Name' 2>/dev/null)
    if [[ -z "$state" || "$state" == "terminated" ]]; then
      echo "  instance $INSTANCE already terminated"
    else
      echo "  terminating $INSTANCE (was: $state)"
      aws ec2 terminate-instances --instance-ids "$INSTANCE" >/dev/null 2>&1
      echo "  waiting for termination (EBS goes with it, DeleteOnTermination=true)"
      command aws --profile "$profile" --region "$region" \
        ec2 wait instance-terminated --instance-ids "$INSTANCE" 2>/dev/null \
        || echo "  WARNING: wait timed out; re-run this script"
    fi
  fi

  # 2. IAM: detach before delete, in the reverse of creation order.
  if [[ -n "${INSTANCE_PROFILE:-}" ]]; then
    aws iam remove-role-from-instance-profile \
      --instance-profile-name "$INSTANCE_PROFILE" --role-name "${ROLE:-}" >/dev/null 2>&1
    if aws iam delete-instance-profile --instance-profile-name "$INSTANCE_PROFILE" \
        >/dev/null 2>&1; then
      echo "  deleted instance profile $INSTANCE_PROFILE"
    else
      aws iam get-instance-profile --instance-profile-name "$INSTANCE_PROFILE" \
        >/dev/null 2>&1 \
        && { echo "  FAILED to delete instance profile $INSTANCE_PROFILE"; failed=1; } \
        || echo "  instance profile $INSTANCE_PROFILE already gone"
    fi
  fi

  if [[ -n "${ROLE:-}" ]]; then
    [[ -n "${ROLE_POLICY:-}" ]] && aws iam delete-role-policy --role-name "$ROLE" \
      --policy-name "$ROLE_POLICY" >/dev/null 2>&1
    if aws iam delete-role --role-name "$ROLE" >/dev/null 2>&1; then
      echo "  deleted role $ROLE"
    else
      aws iam get-role --role-name "$ROLE" >/dev/null 2>&1 \
        && { echo "  FAILED to delete role $ROLE"; failed=1; } \
        || echo "  role $ROLE already gone"
    fi
  fi

  # 3. bucket last, so results can be pulled before cleanup if wanted.
  if [[ -n "${BUCKET:-}" ]]; then
    if command aws --profile "$profile" --region "$region" \
         s3api head-bucket --bucket "$BUCKET" >/dev/null 2>&1; then
      local n
      n=$(command aws --profile "$profile" --region "$region" s3 ls "s3://$BUCKET/" \
            2>/dev/null | wc -l | tr -d ' ')
      if [[ "$n" != "0" ]]; then
        echo "  NOTE: $BUCKET holds $n object(s); download them before this deletes them:"
        echo "        aws --profile $profile --region $region s3 sync s3://$BUCKET/ ./results/"
        if [[ "${FORCE:-0}" != "1" ]]; then
          echo "  SKIPPING bucket deletion. Re-run with FORCE=1 to delete anyway."
          failed=1
        fi
      fi
      if [[ "$n" == "0" || "${FORCE:-0}" == "1" ]]; then
        command aws --profile "$profile" --region "$region" \
          s3 rm "s3://$BUCKET/" --recursive >/dev/null 2>&1
        if aws s3api delete-bucket --bucket "$BUCKET" >/dev/null 2>&1; then
          echo "  deleted bucket $BUCKET"
        else
          echo "  FAILED to delete bucket $BUCKET"; failed=1
        fi
      fi
    else
      echo "  bucket $BUCKET already gone"
    fi
  fi

  # 4. Prove it, rather than asserting it.
  echo "  --- verification"
  local leftover=0
  if [[ -n "${INSTANCE:-}" ]]; then
    local s
    s=$(aws ec2 describe-instances --instance-ids "$INSTANCE" \
      --query 'Reservations[].Instances[].State.Name' 2>/dev/null)
    [[ -z "$s" || "$s" == "terminated" ]] \
      && echo "    instance   : terminated" \
      || { echo "    instance   : STILL $s"; leftover=1; }
  fi
  aws iam get-role --role-name "${ROLE:-none}" >/dev/null 2>&1 \
    && { echo "    role       : STILL EXISTS"; leftover=1; } \
    || echo "    role       : gone"
  command aws --profile "$profile" --region "$region" s3api head-bucket \
    --bucket "${BUCKET:-none}" >/dev/null 2>&1 \
    && { echo "    bucket     : STILL EXISTS"; leftover=1; } \
    || echo "    bucket     : gone"

  # Belt and braces: catch any specsim-tagged instance this manifest did not know about.
  local stray
  stray=$(aws ec2 describe-instances \
    --filters "Name=tag:Project,Values=specsim" \
              "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' 2>/dev/null)
  if [[ -n "$stray" ]]; then
    echo "    WARNING: other live specsim-tagged instances: $stray"
    leftover=1
  fi

  if (( failed || leftover )); then
    echo "  RESULT: INCOMPLETE -- re-run this script"
    return 1
  fi
  echo "  RESULT: clean"
  mv "$manifest" "${manifest}.torn-down"
  return 0
}

rc=0
if [[ "${1:-}" == "--all" ]]; then
  # --all is directory-scoped, so cd is correct here.
  cd "$(dirname "$0")"
  shopt -s nullglob
  found=0
  for m in manifest-*.env; do found=1; teardown_one "$m" || rc=1; done
  (( found )) || echo "no manifests found -- nothing to tear down"
else
  [[ -n "${1:-}" ]] || { echo "usage: $0 <manifest|--all>" >&2; exit 2; }
  # Resolve before any cd: the caller's path is relative to *their* cwd, not ours.
  manifest="$1"
  [[ "$manifest" = /* ]] || manifest="$PWD/$manifest"
  teardown_one "$manifest" || rc=1
fi
exit "$rc"

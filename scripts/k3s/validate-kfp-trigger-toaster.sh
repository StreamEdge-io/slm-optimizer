#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_KFP_NAMESPACE:-kubeflow}"
manifest="${K3S_KFP_TRIGGER_MANIFEST:-infra/k3s/orchestrator/kfp-optimization-trigger.yaml}"
job_name="${K3S_KFP_TRIGGER_JOB:-slm-optimizer-trigger-manual}"
dedupe_job_name="${K3S_KFP_TRIGGER_DEDUPE_JOB:-slm-optimizer-trigger-dedupe}"
evidence_dir="${K3S_KFP_TRIGGER_EVIDENCE_DIR:-}"
expected_workflow_stages=(export kd prune quality-benchmark tinybenchmarks-gate vllm-benchmark)

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/kfp-trigger-validate.log") 2>&1
fi

run kubectl apply -f "$manifest"
run kubectl get cronjob -n "$namespace" slm-optimizer-trigger -o wide
run kubectl delete job -n "$namespace" "$job_name" "$dedupe_job_name" slm-optimizer-trigger-verify --ignore-not-found=true
run kubectl patch configmap -n "$namespace" slm-optimizer-trigger-state \
  --type merge \
  -p '{"data":{"last_payload_hash":"","last_trigger_unix":"0","last_run_id":""}}'
run kubectl create job -n "$namespace" "$job_name" --from=cronjob/slm-optimizer-trigger
run kubectl wait -n "$namespace" --for=condition=complete "job/$job_name" --timeout=900s
trigger_logs="$(kubectl logs -n "$namespace" "job/$job_name")"
echo "$trigger_logs"
run_id="$(printf '%s\n' "$trigger_logs" | awk -F= '/^RUN_ID=/{print $2}' | tail -1)"
payload_hash="$(printf '%s\n' "$trigger_logs" | awk -F= '/^PAYLOAD_HASH=/{print $2}' | tail -1)"

if [[ -z "$run_id" || -z "$payload_hash" ]]; then
  echo "Failed to capture KFP trigger run ID or payload hash" >&2
  exit 1
fi
echo "Captured trigger run ID: $run_id"
echo "Captured payload hash: $payload_hash"
workflow_stages=""
for _ in {1..60}; do
  workflow_json="$(kubectl get workflows.argoproj.io -n "$namespace" -l "pipeline/runid=$run_id" -o json 2>/dev/null || true)"
  if [[ -n "$workflow_json" ]]; then
    workflow_stages="$(
      printf '%s\n' "$workflow_json" \
        | jq -r '.items[].spec.templates[]? | select(.dag.tasks != null) | .dag.tasks[].name' \
        | sort -u \
        | tr '\n' ' '
    )"
  fi
  if [[ -n "$workflow_stages" ]]; then
    break
  fi
  sleep 2
done
for stage in "${expected_workflow_stages[@]}"; do
  if [[ " $workflow_stages " != *" $stage "* ]]; then
    echo "Expected workflow for KFP run $run_id to include stage '$stage'; observed: $workflow_stages" >&2
    exit 1
  fi
done
echo "Validated workflow stages: $workflow_stages"

run kubectl create job -n "$namespace" "$dedupe_job_name" --from=cronjob/slm-optimizer-trigger
run kubectl wait -n "$namespace" --for=condition=complete "job/$dedupe_job_name" --timeout=900s
dedupe_logs="$(kubectl logs -n "$namespace" "job/$dedupe_job_name")"
echo "$dedupe_logs"
if ! printf '%s\n' "$dedupe_logs" | grep -q '^DEDUPED='; then
  echo "Expected duplicate trigger to be deduped" >&2
  exit 1
fi

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: slm-optimizer-trigger-verify
  namespace: $namespace
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      serviceAccountName: pipeline-runner
      containers:
        - name: verify
          image: python:3.11-slim
          command:
            - sh
            - -c
            - |-
              pip install --no-cache-dir kfp==2.15.0 &&
              python - <<'PY'
              import os
              import kfp

              client = kfp.Client(host="http://ml-pipeline.$namespace.svc.cluster.local:8888")
              run = client.get_run(run_id=os.environ["RUN_ID"])
              print(f"VERIFIED_RUN_ID={run.run_id}", flush=True)
              print(f"VERIFIED_STATE={run.state}", flush=True)
              PY
          env:
            - name: RUN_ID
              value: "$run_id"
EOF

run kubectl wait -n "$namespace" --for=condition=complete job/slm-optimizer-trigger-verify --timeout=600s
run kubectl logs -n "$namespace" job/slm-optimizer-trigger-verify

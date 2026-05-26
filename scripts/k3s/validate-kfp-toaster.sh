#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_KFP_NAMESPACE:-kubeflow}"
evidence_dir="${K3S_KFP_EVIDENCE_DIR:-}"
submit_job="${K3S_KFP_SUBMIT_JOB:-kfp-hello-world-submit}"
verify_job="${K3S_KFP_VERIFY_JOB:-kfp-hello-world-verify}"
validator_label="streamedge.io/validator=kfp-toaster"
proxy_agent_wait_seconds="${K3S_KFP_PROXY_AGENT_WAIT_SECONDS:-120}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

wait_for_url() {
  local url="$1"
  local output_file="$2"
  local log_file="$3"
  local description="$4"

  for _ in $(seq 1 60); do
    if curl -fsS "$url" -o "$output_file" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done

  echo "Timed out waiting for $description at $url" >&2
  echo "--- port-forward log ---" >&2
  cat "$log_file" >&2 || true
  return 1
}

wait_for_no_proxy_agent_pods() {
  local deadline
  local pods
  deadline=$((SECONDS + proxy_agent_wait_seconds))

  while true; do
    pods="$(kubectl get pods -n "$namespace" -l app=proxy-agent -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.phase}{" "}{.metadata.deletionTimestamp}{"\n"}{end}')"
    if [[ -z "$pods" ]]; then
      return 0
    fi
    if (( SECONDS >= deadline )); then
      echo "Expected no proxy-agent pods on toaster after scaling Deployment/proxy-agent to 0; observed after ${proxy_agent_wait_seconds}s:" >&2
      printf '%s\n' "$pods" >&2
      return 1
    fi
    echo "Waiting for proxy-agent pods to terminate:" >&2
    printf '%s\n' "$pods" >&2
    sleep 5
  done
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/kfp-validate.log") 2>&1
fi

run kubectl get namespace "$namespace"
run kubectl get crd applications.app.k8s.io workflows.argoproj.io workflowtemplates.argoproj.io
run kubectl get deploy -n "$namespace"
run kubectl get pvc -n "$namespace"
run kubectl get svc -n "$namespace" ml-pipeline ml-pipeline-ui minio-service seaweedfs
run kubectl get deploy -n "$namespace" proxy-agent
proxy_agent_replicas="$(kubectl get deploy -n "$namespace" proxy-agent -o jsonpath='{.spec.replicas}')"
if [[ "$proxy_agent_replicas" != "0" ]]; then
  echo "Expected kubeflow/proxy-agent replicas to be 0 on toaster; observed: $proxy_agent_replicas" >&2
  exit 1
fi
wait_for_no_proxy_agent_pods
run kubectl rollout status deployment -n "$namespace" ml-pipeline --timeout=600s
run kubectl rollout status deployment -n "$namespace" ml-pipeline-ui --timeout=600s
run kubectl rollout status deployment -n "$namespace" metadata-grpc-deployment --timeout=600s
run kubectl rollout status deployment -n "$namespace" mysql --timeout=600s
run kubectl rollout status deployment -n "$namespace" seaweedfs --timeout=600s
run kubectl rollout status deployment -n "$namespace" workflow-controller --timeout=600s

run kubectl delete job -n "$namespace" "$submit_job" "$verify_job" --ignore-not-found=true
run kubectl delete workflow -n "$namespace" -l "$validator_label" --ignore-not-found=true

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $submit_job
  namespace: $namespace
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      serviceAccountName: pipeline-runner
      containers:
        - name: submit
          image: python:3.11-slim
          command:
            - sh
            - -c
            - |-
              pip install --no-cache-dir kfp==2.15.0 &&
              cat >/tmp/submit_pipeline.py <<'PY'
              import json
              import time
              from pathlib import Path

              import kfp
              from kfp import compiler, dsl

              @dsl.component(base_image="python:3.11-slim")
              def hello_world():
                  message = "hello from issue 67"
                  print(message)

              @dsl.pipeline(name="issue-67-hello-world")
              def pipeline():
                  hello_world()

              package_path = "/tmp/issue-67-hello-world.yaml"
              compiler.Compiler().compile(pipeline_func=pipeline, package_path=package_path)
              client = kfp.Client(host="http://ml-pipeline.$namespace.svc.cluster.local:8888")
              experiment = client.create_experiment(name="issue-67-validation")
              run = client.create_run_from_pipeline_package(
                  pipeline_file=package_path,
                  arguments={},
                  run_name=f"issue-67-hello-world-{int(time.time())}",
                  experiment_id=experiment.experiment_id,
              )

              run_id = run.run_id
              Path("/tmp/kfp-run-id").write_text(run_id, encoding="utf-8")
              print(f"RUN_ID={run_id}", flush=True)
              print(json.dumps({"run_id": run_id, "submitted": True}), flush=True)
              PY
              python /tmp/submit_pipeline.py
EOF

run kubectl wait -n "$namespace" --for=condition=complete "job/$submit_job" --timeout=900s
submit_logs="$(kubectl logs -n "$namespace" "job/$submit_job")"
echo "$submit_logs"
run_id="$(printf '%s\n' "$submit_logs" | awk -F= '/^RUN_ID=/{print $2}' | tail -1)"

if [[ -z "$run_id" ]]; then
  echo "Failed to capture KFP run ID" >&2
  exit 1
fi
echo "Captured KFP run ID: $run_id"

workflow=""
for _ in $(seq 1 60); do
  workflow="$(kubectl get workflows.argoproj.io -n "$namespace" -l "pipeline/runid=$run_id" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  if [[ -n "$workflow" ]]; then
    break
  fi
  sleep 2
done

if [[ -z "$workflow" ]]; then
  echo "Failed to find Argo Workflow for KFP run ID $run_id" >&2
  exit 1
fi
echo "Captured Argo Workflow: $workflow"
run kubectl label workflow -n "$namespace" "$workflow" "$validator_label" --overwrite

patch_file="$(mktemp)"
kubectl get workflow -n "$namespace" "$workflow" -o json | python3 -c '
import json
import sys

obj = json.load(sys.stdin)
ops = []

def esc(value):
    return value.replace("~", "~0").replace("/", "~1")

def walk(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}/{esc(key)}"
            if key == "runAsNonRoot" and child is True:
                ops.append({"op": "replace", "path": child_path, "value": False})
            else:
                walk(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            walk(child, f"{path}/{index}")

walk(obj.get("spec", {}), "/spec")
print(json.dumps(ops))
' >"$patch_file"

if [[ "$(cat "$patch_file")" != "[]" ]]; then
  run kubectl patch workflow -n "$namespace" "$workflow" --type=json -p "$(cat "$patch_file")"
  run kubectl delete pod -n "$namespace" -l "workflows.argoproj.io/workflow=$workflow" --ignore-not-found=true
fi
rm -f "$patch_file"

run kubectl wait -n "$namespace" --for=jsonpath='{.status.phase}'=Succeeded "workflow/$workflow" --timeout=900s
run kubectl get workflow -n "$namespace" "$workflow" -o wide

run kubectl rollout restart deployment -n "$namespace" ml-pipeline
run kubectl rollout status deployment -n "$namespace" ml-pipeline --timeout=600s

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $verify_job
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
              if str(run.state) != "SUCCEEDED":
                  raise SystemExit("KFP run state did not survive API restart as SUCCEEDED")
              PY
          env:
            - name: RUN_ID
              value: "$run_id"
EOF

run kubectl wait -n "$namespace" --for=condition=complete "job/$verify_job" --timeout=600s
run kubectl logs -n "$namespace" "job/$verify_job"

ui_log="$(mktemp)"
ui_health="$(mktemp)"
kubectl -n "$namespace" port-forward svc/ml-pipeline-ui 18080:80 >"$ui_log" 2>&1 &
ui_pid="$!"
trap 'kill "$ui_pid" >/dev/null 2>&1 || true; rm -f "$ui_log" "$ui_health"' EXIT
wait_for_url "http://127.0.0.1:18080/" "$ui_health" "$ui_log" "KFP UI"
echo "KFP UI reachable at http://127.0.0.1:18080"

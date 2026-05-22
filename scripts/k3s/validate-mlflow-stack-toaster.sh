#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
client_secret_namespace="${K3S_MLFLOW_CLIENT_SECRET_NAMESPACE:-slm-training}"
client_secret_name="${K3S_MLFLOW_CLIENT_SECRET_NAME:-mlflow-stack-secrets}"
evidence_dir="${K3S_MLFLOW_EVIDENCE_DIR:-}"
smoke_job="${K3S_MLFLOW_SMOKE_JOB:-mlflow-smoke-run}"
verify_job="${K3S_MLFLOW_VERIFY_JOB:-mlflow-verify-run}"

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

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/mlflow-stack-validate.log") 2>&1
fi

run kubectl get secret -n "$namespace" mlflow-stack-secrets
run kubectl get secret -n "$client_secret_namespace" "$client_secret_name"
run test "$(kubectl get secret -n "$client_secret_namespace" "$client_secret_name" -o 'go-template={{ if index .data "minio-access-key-id" }}present{{ end }}')" = present
run test "$(kubectl get secret -n "$client_secret_namespace" "$client_secret_name" -o 'go-template={{ if index .data "minio-secret-access-key" }}present{{ end }}')" = present
run kubectl rollout status statefulset -n "$namespace" postgresql --timeout=300s
run kubectl rollout status statefulset -n "$namespace" minio --timeout=300s
run kubectl wait -n "$namespace" --for=condition=complete job/minio-create-buckets --timeout=300s
run kubectl rollout status deployment -n "$namespace" mlflow --timeout=600s
run kubectl rollout status deployment -n "$namespace" optuna-dashboard --timeout=600s
run kubectl get pvc -n "$namespace"
run kubectl get svc -n "$namespace"

run kubectl delete job -n "$namespace" "$smoke_job" "$verify_job" --ignore-not-found=true

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $smoke_job
  namespace: $namespace
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: smoke
          image: python:3.11-slim
          command:
            - sh
            - -c
            - |-
              pip install --no-cache-dir mlflow==2.17.2 psycopg2-binary boto3 &&
              python - <<'PY'
              from pathlib import Path
              from mlflow.tracking import MlflowClient
              import mlflow
              import os

              mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
              mlflow.set_experiment("issue-52-validation")
              with mlflow.start_run(run_name="issue-52-smoke") as run:
                  mlflow.log_param("issue", "52")
                  mlflow.log_param("backend_store", "postgresql")
                  mlflow.log_metric("validation_score", 1.0)
                  artifact = Path("/tmp/sample-artifact.txt")
                  artifact.write_text("issue-52 artifact persisted in minio\n", encoding="utf-8")
                  mlflow.log_artifact(str(artifact))
                  client = MlflowClient()
                  Path("/tmp/downloaded").mkdir(parents=True, exist_ok=True)
                  downloaded = client.download_artifacts(run.info.run_id, "sample-artifact.txt", "/tmp/downloaded")
                  print(f"RUN_ID={run.info.run_id}", flush=True)
                  print(f"ARTIFACT_URI={run.info.artifact_uri}", flush=True)
                  print(f"DOWNLOADED={Path(downloaded).read_text(encoding='utf-8').strip()}", flush=True)
              PY
          env:
            - name: MLFLOW_TRACKING_URI
              value: http://mlflow.$namespace.svc.cluster.local:5000
            - name: MLFLOW_S3_ENDPOINT_URL
              value: http://minio.$namespace.svc.cluster.local:9000
            - name: AWS_ACCESS_KEY_ID
              valueFrom:
                secretKeyRef:
                  name: mlflow-stack-secrets
                  key: minio-access-key-id
            - name: AWS_SECRET_ACCESS_KEY
              valueFrom:
                secretKeyRef:
                  name: mlflow-stack-secrets
                  key: minio-secret-access-key
EOF

run kubectl wait -n "$namespace" --for=condition=complete "job/$smoke_job" --timeout=600s
smoke_logs="$(kubectl logs -n "$namespace" "job/$smoke_job")"
echo "$smoke_logs"
run_id="$(printf '%s\n' "$smoke_logs" | awk -F= '/^RUN_ID=/{print $2}' | tail -1)"
artifact_uri="$(printf '%s\n' "$smoke_logs" | awk -F= '/^ARTIFACT_URI=/{print $2}' | tail -1)"

if [[ -z "$run_id" || -z "$artifact_uri" ]]; then
  echo "Failed to capture MLflow run ID or artifact URI" >&2
  exit 1
fi
echo "Captured MLflow run ID: $run_id"
echo "Captured artifact URI: $artifact_uri"

run kubectl rollout restart statefulset -n "$namespace" postgresql
run kubectl rollout restart statefulset -n "$namespace" minio
run kubectl rollout restart deployment -n "$namespace" mlflow
run kubectl rollout status statefulset -n "$namespace" postgresql --timeout=300s
run kubectl rollout status statefulset -n "$namespace" minio --timeout=300s
run kubectl rollout status deployment -n "$namespace" mlflow --timeout=600s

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
      containers:
        - name: verify
          image: python:3.11-slim
          command:
            - sh
            - -c
            - |-
              pip install --no-cache-dir mlflow==2.17.2 psycopg2-binary boto3 &&
              python - <<'PY'
              from pathlib import Path
              from mlflow.tracking import MlflowClient
              import os

              client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
              run = client.get_run(os.environ["RUN_ID"])
              if run.data.params.get("issue") != "52":
                  raise SystemExit("MLflow run metadata was not persisted")
              Path("/tmp/verified").mkdir(parents=True, exist_ok=True)
              downloaded = client.download_artifacts(os.environ["RUN_ID"], "sample-artifact.txt", "/tmp/verified")
              content = Path(downloaded).read_text(encoding="utf-8").strip()
              print(f"VERIFIED_RUN_ID={run.info.run_id}", flush=True)
              print(f"VERIFIED_ARTIFACT={content}", flush=True)
              if content != "issue-52 artifact persisted in minio":
                  raise SystemExit("Downloaded artifact content mismatch")
              PY
          env:
            - name: RUN_ID
              value: "$run_id"
            - name: MLFLOW_TRACKING_URI
              value: http://mlflow.$namespace.svc.cluster.local:5000
            - name: MLFLOW_S3_ENDPOINT_URL
              value: http://minio.$namespace.svc.cluster.local:9000
            - name: AWS_ACCESS_KEY_ID
              valueFrom:
                secretKeyRef:
                  name: mlflow-stack-secrets
                  key: minio-access-key-id
            - name: AWS_SECRET_ACCESS_KEY
              valueFrom:
                secretKeyRef:
                  name: mlflow-stack-secrets
                  key: minio-secret-access-key
EOF

run kubectl wait -n "$namespace" --for=condition=complete "job/$verify_job" --timeout=600s
run kubectl logs -n "$namespace" "job/$verify_job"

mlflow_log="$(mktemp)"
mlflow_health="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow 15000:5000 >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
trap 'kill "$mlflow_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log" "$mlflow_health"' EXIT
wait_for_url "http://127.0.0.1:15000/health" "$mlflow_health" "$mlflow_log" "MLflow local UI path"
echo "MLflow UI reachable at http://127.0.0.1:15000"

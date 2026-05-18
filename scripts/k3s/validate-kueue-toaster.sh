#!/usr/bin/env bash
set -euo pipefail

kueue_namespace="${K3S_KUEUE_NAMESPACE:-kueue-system}"
eval_namespace="${K3S_KUEUE_EVAL_NAMESPACE:-slm-eval}"
queue_name="${K3S_KUEUE_EVAL_QUEUE:-eval-gpu}"
active_job="${K3S_KUEUE_ACTIVE_JOB:-kueue-eval-active}"
pending_job="${K3S_KUEUE_PENDING_JOB:-kueue-eval-pending}"
evidence_dir="${K3S_KUEUE_EVIDENCE_DIR:-}"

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
  exec > >(tee "$evidence_dir/kueue-validate.log") 2>&1
fi

cleanup() {
  kubectl delete job -n "$eval_namespace" "$active_job" "$pending_job" --ignore-not-found=true >/dev/null 2>&1 || true
}
trap cleanup EXIT

run kubectl rollout status deployment -n "$kueue_namespace" kueue-controller-manager --timeout=180s
run kubectl get pods -n "$kueue_namespace" -o wide
run kubectl get resourceflavor toaster-gpu -o yaml
run kubectl get clusterqueue slm-training -o yaml
run kubectl get clusterqueue slm-eval-gpu -o yaml
run kubectl get localqueue -A

cleanup

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $active_job
  namespace: $eval_namespace
  labels:
    kueue.x-k8s.io/queue-name: $queue_name
spec:
  suspend: true
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      runtimeClassName: nvidia
      containers:
        - name: cuda
          image: nvidia/cuda:12.4.0-base-ubuntu22.04
          command: ["bash", "-c", "nvidia-smi && sleep 120"]
          resources:
            requests:
              cpu: "1"
              memory: 1Gi
              nvidia.com/gpu: "1"
            limits:
              cpu: "1"
              memory: 1Gi
              nvidia.com/gpu: "1"
EOF

run kubectl wait -n "$eval_namespace" --for=jsonpath='{.spec.suspend}'=false "job/$active_job" --timeout=180s
for _ in $(seq 1 60); do
  if kubectl get pod -n "$eval_namespace" -l "job-name=$active_job" -o name | grep -q .; then
    break
  fi
  sleep 2
done
run kubectl get pod -n "$eval_namespace" -l "job-name=$active_job" -o wide
run kubectl wait -n "$eval_namespace" --for=condition=Ready pod -l "job-name=$active_job" --timeout=180s
run kubectl logs -n "$eval_namespace" -l "job-name=$active_job" --tail=40

cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $pending_job
  namespace: $eval_namespace
  labels:
    kueue.x-k8s.io/queue-name: $queue_name
spec:
  suspend: true
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      runtimeClassName: nvidia
      containers:
        - name: cuda
          image: nvidia/cuda:12.4.0-base-ubuntu22.04
          command: ["bash", "-c", "nvidia-smi && sleep 30"]
          resources:
            requests:
              cpu: "1"
              memory: 1Gi
              nvidia.com/gpu: "1"
            limits:
              cpu: "1"
              memory: 1Gi
              nvidia.com/gpu: "1"
EOF

sleep 10
run kubectl get workloads -n "$eval_namespace" -o wide
run kubectl get job -n "$eval_namespace" "$pending_job" -o yaml
run python3 - "$eval_namespace" "$pending_job" <<'PY'
import subprocess
import sys
import yaml

namespace, job = sys.argv[1:]
payload = subprocess.check_output(
    ["kubectl", "get", "job", "-n", namespace, job, "-o", "yaml"],
    text=True,
)
job_obj = yaml.safe_load(payload)

if job_obj["spec"].get("suspend") is not True:
    raise SystemExit("pending quota-exhaustion job was admitted unexpectedly")

print("Pending quota-exhaustion job remains suspended as expected")
PY

run kubectl get clusterqueue slm-eval-gpu -o yaml

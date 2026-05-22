#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
manifest="${K3S_MLFLOW_MANIFEST:-infra/k3s/orchestrator/mlflow-stack.yaml}"
secret_name="${K3S_MLFLOW_SECRET_NAME:-mlflow-stack-secrets}"
client_secret_namespace="${K3S_MLFLOW_CLIENT_SECRET_NAMESPACE:-slm-training}"
client_secret_name="${K3S_MLFLOW_CLIENT_SECRET_NAME:-$secret_name}"
sync_client_secret=true
reset=false

usage() {
  cat <<'EOF'
Usage: scripts/k3s/deploy-mlflow-stack-toaster.sh [--reset]

Deploy the toaster MLflow stack with generated Kubernetes credentials.

Options:
  --reset   Delete and recreate the namespace, PVCs, credentials, and stack.

Environment:
  K3S_MLFLOW_NAMESPACE    Namespace to deploy into. Default: mlflow
  K3S_MLFLOW_MANIFEST     Manifest path. Default: infra/k3s/orchestrator/mlflow-stack.yaml
  K3S_MLFLOW_SECRET_NAME  Secret name. Default: mlflow-stack-secrets
  K3S_MLFLOW_CLIENT_SECRET_NAMESPACE
                         Namespace for workload client Secret. Default: slm-training
  K3S_MLFLOW_CLIENT_SECRET_NAME
                         Workload client Secret name. Default: K3S_MLFLOW_SECRET_NAME
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reset)
      reset=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Required command not found: $1" >&2
    exit 1
  fi
}

random_secret() {
  openssl rand -base64 48 | tr -d '\n' | tr '/+' '_-' | cut -c1-48
}

secret_data() {
  local key="$1"
  kubectl get secret -n "$namespace" "$secret_name" -o "go-template={{ index .data \"$key\" }}"
}

require_command kubectl
require_command openssl

if [[ ! -f "$manifest" ]]; then
  echo "Manifest not found: $manifest" >&2
  exit 1
fi

if [[ "$reset" == true ]] && kubectl get namespace "$namespace" >/dev/null 2>&1; then
  echo "Deleting namespace $namespace to reset MLflow stack credentials and PVCs."
  kubectl delete namespace "$namespace" --wait=true
fi

if [[ "$client_secret_namespace" == "$namespace" && "$client_secret_name" == "$secret_name" ]]; then
  sync_client_secret=false
fi

kubectl create namespace "$namespace" --dry-run=client -o yaml | kubectl apply -f -

if kubectl get secret -n "$namespace" "$secret_name" >/dev/null 2>&1; then
  echo "Secret $namespace/$secret_name already exists; preserving current credentials."
  echo "Run with --reset to recreate credentials and persistent volumes."
else
  echo "Creating generated Secret $namespace/$secret_name."
  postgres_password="$(random_secret)"
  mlflow_db_password="$(random_secret)"
  optuna_db_password="$(random_secret)"
  minio_access_key_id="minio-$(openssl rand -hex 8)"
  minio_secret_access_key="$(random_secret)"

  kubectl create secret generic "$secret_name" \
    --namespace "$namespace" \
    --from-literal=postgres-password="$postgres_password" \
    --from-literal=mlflow-db-password="$mlflow_db_password" \
    --from-literal=optuna-db-password="$optuna_db_password" \
    --from-literal=minio-access-key-id="$minio_access_key_id" \
    --from-literal=minio-secret-access-key="$minio_secret_access_key" \
    --dry-run=client \
    -o yaml | kubectl apply -f -
fi

if [[ "$sync_client_secret" == true ]]; then
  echo "Syncing MinIO client Secret $client_secret_namespace/$client_secret_name from $namespace/$secret_name."
  kubectl create namespace "$client_secret_namespace" --dry-run=client -o yaml | kubectl apply -f -
  minio_access_key_id_data="$(secret_data minio-access-key-id)"
  minio_secret_access_key_data="$(secret_data minio-secret-access-key)"

  if [[ -z "$minio_access_key_id_data" || -z "$minio_secret_access_key_data" ]]; then
    echo "Failed to read MinIO key data from Secret $namespace/$secret_name." >&2
    exit 1
  fi

  cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Secret
metadata:
  name: $client_secret_name
  namespace: $client_secret_namespace
  labels:
    app.kubernetes.io/name: mlflow
    app.kubernetes.io/component: client-credentials
    slm.streamedge.io/managed-by: deploy-mlflow-stack-toaster
  annotations:
    slm.streamedge.io/source-secret: $namespace/$secret_name
type: Opaque
data:
  minio-access-key-id: $minio_access_key_id_data
  minio-secret-access-key: $minio_secret_access_key_data
EOF
else
  echo "Client Secret target matches stack Secret $namespace/$secret_name; using stack Secret directly."
fi

kubectl apply -f "$manifest"

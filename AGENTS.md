# AGENTS.md

This repository uses GitHub Projects, issues, and draft PRs as the operating system for development. Follow these rules when implementing issue work.

## Issue Queue Workflow

- Use the GitHub Project Ready queue as the source of truth for what to work next.
- Work one non-epic issue at a time.
- Sort Ready work by roadmap prefix in the title, then issue number.
- If a Ready item is an epic, do not create an implementation branch for the epic itself. Expand it into its open non-epic sub-issues and work those in roadmap order.
- For epics that are `In progress`, move associated backlog sub-issues to `Ready` before continuing implementation work.
- Move the selected work issue to `In progress` before implementation begins.
- After opening a PR or draft PR, move the issue from `In progress` to `In review`.
- Leave epics branchless unless the user explicitly asks for epic-level documentation or metadata work.

## Branching And PRs

- Base issue branches on `main`.
- Use one branch and one PR per non-epic issue.
- Use branch names in this form: `issue/<number>-<short-kebab-title>`.
- Before creating a branch, check whether the issue already has a linked development branch. Reuse an existing linked branch instead of creating a duplicate.
- Do not batch unrelated issue work into one branch or PR.
- Prefer draft PRs until the user explicitly asks to mark them ready.
- PR bodies must include `Closes #<issue-number>`.
- PR bodies must map the issue acceptance criteria to concrete validation evidence.
- Do not amend and force-push unless the user explicitly asks for it. If review feedback requires changes, make a new commit on the branch.

## Acceptance Criteria And Validation

- Treat acceptance criteria as the definition of done.
- Do not stop at implementation. Validate that each criterion is met or document the remaining gap clearly.
- Prefer live, end-to-end validation on the toaster k3s cluster for infrastructure, observability, GPU, orchestration, and storage issues.
- For documentation-only changes, run available markdown, link, or static checks.
- For Kubernetes and infrastructure changes, run the appropriate live or dry-run checks: manifest apply, kustomize/Helm rendering, rollout status, smoke jobs, Prometheus/Grafana/Loki checks, or service access checks.
- For code changes, run targeted unit, integration, or smoke tests appropriate to the touched surface.
- Capture validation output in PR descriptions, including command names, observed IDs, URLs, statuses, and how each result proves an acceptance criterion.
- Keep local evidence artifacts outside the repository, typically under `/tmp`.

## Cluster And Operations

- Use the toaster k3s cluster for POC validation when the issue concerns k3s, GPU workloads, monitoring, Kueue, MLflow, Kubeflow Pipelines, Loki, Grafana, or related platform services.
- Prefer checked-in scripts for repeatable installs and validation. If a manual command is needed, turn it into a script or runbook when it is part of the acceptance path.
- Use port-forwarding for local access unless ingress has been explicitly installed and documented.
- Do not assume ingress exists. The toaster k3s config disables Traefik by default.
- Do not commit kubeconfigs, tokens, decoded secrets, or evidence directories.
- When reading cluster secrets for local access, name the Kubernetes Secret and key that stores the value.

## GitHub And Project Hygiene

- Authenticate GitHub CLI before queue, status, branch, PR, or project operations.
- Prefer GitHub CLI or the GitHub connector for issue, PR, and project state.
- Keep issue project status accurate as work progresses.
- Confirm branch linkage after creating or checking out an issue branch.
- After pushing, confirm the remote branch and PR exist.
- At handoff, report issue number, PR number, branch, validation summary, and current project status.

## Working Tree Hygiene

- Before starting an issue, check the working tree.
- Do not revert or modify unrelated user files.
- Ignore unrelated local files such as IDE metadata or ad hoc test manifests unless the user asks to handle them.
- Stage only files that belong to the current issue.
- Keep commits narrowly scoped to the current issue.

## Collaboration Pattern

- When the user challenges status, testing, or completeness, re-check the actual repo, cluster, or GitHub state before answering.
- If blocked by sudo, authentication, cluster access, or project permissions, surface the exact blocker and continue once the user resolves it.
- Favor observable outcomes over assumptions: install it, run it, capture evidence, map it to acceptance criteria, open the PR, and move the project status.

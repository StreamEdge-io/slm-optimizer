# AGENTS.md

This repository uses GitHub Projects, issues, and draft PRs as the operating system for development. Follow these rules when implementing issue work.

## Issue Queue Workflow

- Use the GitHub Project Ready queue as the source of truth for what to work next.
- Work one non-epic issue at a time.
- Sort Ready work by roadmap prefix in the title, then issue number.
- If a Ready item is an epic, do not create an implementation branch for the epic itself. Expand it into its open non-epic sub-issues and work those in roadmap order.
- For epics that are `In progress`, move associated backlog sub-issues to `Ready` before continuing implementation work.
- When creating a sub-issue for an epic, attach it to the epic using GitHub's sub-issue relationship immediately after creation. Do not rely only on issue-body links or checklists.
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
- PRs must be attached to their associated issue. After opening a PR, confirm the issue Development section shows the PR; if GitHub does not auto-link it, add an explicit issue comment linking the PR and explaining any stacked-branch context.
- PR bodies must put `Fixes #<issue-number>` on the first line and also include `Closes #<issue-number>`, `Refs #<issue-number>`, and the full issue URL for the associated issue.
- PRs must be attached to their associated issue. After opening a PR, confirm the issue Development section or PR `closingIssuesReferences` shows the PR-to-issue link before moving the issue to `In review`.
- If GitHub does not auto-link a stacked PR, retarget the PR to `main` for GitHub issue attachment, keep the stacked dependency clear in the PR callout, and re-check `closingIssuesReferences`. Add an explicit issue comment only if the PR still cannot be attached.
- PR bodies must map the issue acceptance criteria to concrete validation evidence.
- Do not amend and force-push unless the user explicitly asks for it. If review feedback requires changes, make a new commit on the branch.

## Stacked Branches

- Prefer non-stacked branches from `main`. Use a stacked branch only when the next issue is blocked on unmerged scaffolding or APIs from an earlier issue and waiting would halt useful progress.
- Before creating a stacked branch, state why stacking is necessary and identify the parent branch or PR.
- A stacked issue branch must still contain only that issue's work. Do not use stacking as a reason to batch unrelated acceptance criteria.
- Name stacked branches with the same issue format: `issue/<number>-<short-kebab-title>`.
- Open stacked PRs as draft PRs against their parent branch. Retarget the PR to `main` after the parent PR merges.
- Add the `stacked` label to the issue and PR so the project dashboard can be filtered and reviewers can see that the work depends on another branch.
- The PR body must include a clear stacked-callout block near the top with the parent PR, parent branch, current base branch, and an explicit warning not to merge before the parent PR.
- The PR body must include a `Safe Merge Order` section: merge the parent first, update the stacked branch from `main`, retarget the PR to `main`, re-run validation, remove the `stacked` label if it is no longer stacked, and merge only when the diff against `main` contains only the child issue's work.
- Do not move a stacked issue to `In review` until its draft PR exists and the `stacked` label has been applied.
- After the parent PR merges, rebase or merge from `main`, retarget the stacked PR to `main`, remove the `stacked` label if it is no longer stacked, and update the PR body.

- Prefer opening stacked PRs as draft PRs against their parent branch for focused review. If GitHub does not attach the PR to the issue, retarget the PR to `main` and preserve the parent dependency in the stacked callout and safe merge order.
- Add the `stacked` label to the issue and PR so the project dashboard can be filtered and reviewers can see that the work depends on another branch.
- The PR body must include a clear stacked-callout block near the top with the parent PR, parent branch, current base branch, and an explicit warning not to merge before the parent PR. If the base is `main` for issue attachment, say so and tell reviewers to review after the parent merges or compare manually against the parent branch.
- The PR body must include a `Safe Merge Order` section: merge the parent first, update the stacked branch from `main`, re-run validation, confirm issue attachment still works, remove the `stacked` label if it is no longer stacked, and merge only when the diff against `main` contains only the child issue's work.
- Do not move a stacked issue to `In review` until its draft PR exists and the `stacked` label has been applied.
- After the parent PR merges, rebase or merge from `main`, retarget the stacked PR to `main`, remove the `stacked` label if it is no longer stacked, and update the PR body.

- PR bodies must include `Closes #<issue-number>`.
- PR bodies must map the issue acceptance criteria to concrete validation evidence.
- Do not amend and force-push unless the user explicitly asks for it. If review feedback requires changes, make a new commit on the branch.

## Acceptance Criteria And Validation

- Treat acceptance criteria as the definition of done.
- Do not stop at implementation. Validate that each criterion is met or document the remaining gap clearly.
- Store Architecture Decision Records in `docs/ADR`. ADR filenames must include `ADR`, the ADR number, and a few words that briefly describe the contents at a high level, for example `ADR-0002-triton-qwen-candidate-compatibility.md`.
- Optimization architecture changes that affect Qwen search steps 1-8 must update `docs/architecture/qwen-optimization-search-architecture.md` and append a version-table entry in the same PR. Optimization concerns include search-space construction, legality filtering, stratification, scoring/ranking, candidate-pool selection, recipe-bundle catalog generation, Optuna/NSGA-II decision variables, adaptive search behavior, and search execution semantics.
- Prefer live, end-to-end validation on the toaster k3s cluster for infrastructure, observability, GPU, orchestration, and storage issues.
- For documentation-only changes, run available markdown, link, or static checks.
- For Kubernetes and infrastructure changes, run the appropriate live or dry-run checks: manifest apply, kustomize/Helm rendering, rollout status, smoke jobs, Prometheus/Grafana/Loki checks, or service access checks.
- For code changes, run targeted unit, integration, or smoke tests appropriate to the touched surface.
- Capture validation output in PR descriptions, including command names, observed IDs, URLs, statuses, and how each result proves an acceptance criterion.
- Keep local evidence artifacts outside the repository, typically under `/tmp`.

## Cluster And Operations

- Use the toaster k3s cluster for POC validation when the issue concerns k3s, GPU workloads, monitoring, Kueue, MLflow, Kubeflow Pipelines, Loki, Grafana, or related platform services.
- Prefer checked-in scripts for repeatable installs and validation. If a manual command is needed, turn it into a script or runbook when it is part of the acceptance path.
- For toaster k3s image testing, prefer the checked-in containerd-native image build path, such as `scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh`, so large GPU images are built directly into the k3s containerd image store. Docker and k3s use separate image stores on toaster, and local registries create another copy of large CUDA/vLLM layers. Treat Docker tar transfer paths such as `docker save <image>:<tag> | sudo k3s ctr images import -` as deprecated fallbacks that require explicit justification and validation evidence, then reference the imported image from the Job with `imagePullPolicy: IfNotPresent` or `Never` as appropriate.
- Do not use mutable tags such as `latest` for k3s validation Jobs. Use a unique content-oriented tag, for example `<component>:<issue>-<YYYYMMDDHHMM>-<short-sha>`, or a digest-pinned image reference. Record the exact image reference and image ID/digest in validation notes.
- Do not start or push large GPU images to ad hoc local registries on toaster unless direct k3s containerd import is unavailable and the user explicitly approves the extra disk usage.
- After importing a large image into k3s containerd, inspect Docker, registry, and k3s image stores and remove duplicate local copies that are no longer needed before continuing long soak validation.
- Use port-forwarding for local access unless ingress has been explicitly installed and documented.
- Do not assume ingress exists. The toaster k3s config disables Traefik by default.
- Do not commit kubeconfigs, tokens, decoded secrets, or evidence directories.
- When reading cluster secrets for local access, name the Kubernetes Secret and key that stores the value.

## Secrets And Credentials

- Never commit secrets in cleartext. This includes GitHub tokens, cloud keys, kubeconfigs, database passwords, API keys, bearer tokens, private keys, cookies, `.env` files, decoded Kubernetes Secrets, and generated evidence containing credentials.
- Use placeholders such as `<REDACTED>`, environment variable names, Kubernetes Secret names and keys, or documented secret creation commands instead of real values.
- Before staging or committing, inspect the diff for credential-shaped values with `git diff --staged` and targeted searches for common secret markers such as `token`, `password`, `secret`, `api_key`, `authorization`, `private key`, `kubeconfig`, and `BEGIN`.
- If a secret scanner is available, run it before pushing credential-adjacent changes. Prefer repo-provided scanners or common tools such as `gitleaks` when installed.
- Do not paste user-provided tokens or passwords into committed files, PR bodies, issue comments, runbooks, or logs. Refer to the secret by storage location, for example `Secret/mlflow-postgresql.auth.password`.
- If a secret is accidentally staged, unstage it and replace it with a placeholder before committing. If a secret is committed or pushed, stop work, notify the user, rotate the credential, and remove the secret from history only with explicit approval.

## GitHub And Project Hygiene

- Authenticate GitHub CLI before queue, status, branch, PR, or project operations.
- Prefer GitHub CLI or the GitHub connector for issue, PR, and project state.
- Keep issue project status accurate as work progresses.
- Confirm branch linkage after creating or checking out an issue branch.
- Confirm PR linkage after opening a PR or draft PR.
- Confirm PR linkage after opening a PR or draft PR. For stacked PRs, verify `closingIssuesReferences` after any base-branch change.
- When addressing actionable issue or PR review comments that need resolution, reply directly to each relevant comment thread with the applied fix and validation evidence before resolving the thread or marking the PR ready for review.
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

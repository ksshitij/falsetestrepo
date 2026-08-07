# AI Multi-Agent Code Review — live PR test bed

A scratch repository used to exercise the **AI Multi-Agent Code Review System**
against real GitHub pull requests. No external server needed — the review
pipeline is bundled in [`./app`](./app) and runs inside GitHub Actions.

## How it works

Open a PR (or push commits to one) and the **AI Code Review** workflow starts
automatically:

1. The pipeline (triage → code review / security / summarizer → synthesize)
   fetches the PR diff and analyzes it with several agent models.
2. Findings are posted as **inline review comments** on the PR by the workflow's
   `GITHUB_TOKEN`.
3. The check completes with the summary + finding count in the Actions log.

`main.py` intentionally contains a **SQL injection** and a **hardcoded
credential** so a first PR is easy to demo.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `LLM_API_KEY` | **repository secret** | *(unset)* |
| `LLM_BASE_URL` | **repository variable** | `https://genailab.tcs.in/v1` |

Without `LLM_API_KEY` the review runs on the **offline mock engine** (fast,
deterministic, no API cost). Add the secret to enable real LLM reviews:

```
Repo Settings → Secrets and variables → Actions → New repository secret
  Name: LLM_API_KEY
  Secret: <your TCS GenAI Lab API key>
```

To block merges when a critical issue is found, add `--fail-on-severity critical`
to the workflow's `run:` block (see the comment in the workflow file).

# Manage My Gmail

Organize your cluttered Gmail inbox using local ML. Emails are semantically clustered using embeddings from [Ollama](https://ollama.com) and automatically labeled — everything runs on your machine, no data leaves your network.

## How It Works

```
Fetch inbox emails
       |
       v
Embed each email (sender + subject + snippet)
using nomic-embed-text via Ollama
       |
       v
Cluster embeddings with HDBSCAN
(auto-discovers groups, no predefined categories)
       |
       v
Name each cluster with llama3.2:3b
("Package Delivery Updates", "GitHub Notifications", ...)
       |
       v
Preview plan → confirm → apply Gmail labels
```

Unlike regex or keyword-based filters, the embedding model understands meaning — "Your order has shipped" and "Delivery update for your package" land in the same cluster even though the words are different.

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Ollama](https://ollama.com) installed and running
- A Google Cloud project with the Gmail API enabled

### Ollama Models

Pull the required models before first run:

```bash
ollama pull nomic-embed-text   # embeddings (~274 MB)
ollama pull llama3.2:3b        # cluster naming (~2 GB)
```

### Gmail API Credentials

1. Go to the [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project (or select an existing one)
3. Enable the **Gmail API** under APIs & Services
4. Create **OAuth 2.0 Client ID** credentials (Desktop app type)
5. Download the JSON and save it as `credentials.json` in the project root

On first run, a browser window will open for Google sign-in. The resulting token is saved locally as `token.json` for subsequent runs.

## Setup

```bash
git clone <repo-url>
cd manage-my-gmail
uv sync
```

## Usage

```bash
# Dry-run: preview the organization plan without making changes
uv run python main.py

# Apply: create labels and move emails out of inbox
uv run python main.py --apply

# Process only the first 100 emails
uv run python main.py --max 100

# Require at least 3 emails to form a cluster
uv run python main.py --min-cluster 3

# Use different Ollama models
uv run python main.py --embed-model mxbai-embed-large --llm-model llama3.1:8b
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--apply` | off | Apply changes (default is dry-run preview) |
| `--max N` | 500 | Maximum number of inbox emails to process |
| `--min-cluster N` | 2 | Minimum emails needed to form a cluster |
| `--embed-model` | `nomic-embed-text` | Ollama model for generating embeddings |
| `--llm-model` | `llama3.2:3b` | Ollama model for naming clusters |

### Example Output

```
  Fetched 247 emails from inbox.
  Generating embeddings with nomic-embed-text...
  Got 247 embeddings of dimension 768.
  Clustering 247 emails...
  Found 12 clusters, 34 unclustered emails.
  Naming 12 clusters with llama3.2:3b...

============================================================
  ORGANIZATION PLAN
============================================================

  [GitHub Notifications] — 48 emails
    - GitHub: [repo] Fix null pointer in auth middleware
    - GitHub: [repo] Add retry logic to API client
    ... and 46 more

  [Shopping Receipts] — 31 emails
    - Amazon: Your order has been delivered
    - Apple: Your receipt from Apple
    ... and 29 more

  [Newsletter Digests] — 22 emails
    - TLDR: TLDR Web Dev 2026-04-10
    - Hacker Newsletter: Issue #412
    ... and 20 more

============================================================
  213 emails to organize | 34 staying in inbox
============================================================

  This was a DRY RUN. No changes were made.
  Run with --apply to organize your inbox.
```

## Project Structure

```
manage-my-gmail/
├── main.py            # All logic: auth, fetch, embed, cluster, label
├── pyproject.toml     # Project config and dependencies
├── credentials.json   # Gmail OAuth credentials (not committed)
├── token.json         # Auth token generated on first run (not committed)
└── uv.lock            # Locked dependencies
```

## How the ML Pipeline Works

1. **Embedding** — Each email's sender, subject, and snippet are combined into a text string and passed to `nomic-embed-text`. This produces a 768-dimensional vector that captures the semantic meaning of the email.

2. **Clustering** — HDBSCAN (Hierarchical Density-Based Spatial Clustering) groups these vectors by cosine similarity. Unlike K-Means, it doesn't need the number of clusters specified upfront — it discovers them automatically. Emails that don't fit any cluster are left in the inbox as "noise".

3. **Naming** — For each cluster, a sample of emails is sent to `llama3.2:3b` with a prompt asking for a short, descriptive Gmail label name. The LLM reads the senders and subjects and produces something human-readable like "GitHub Notifications" or "Shipping Updates".

## License

MIT

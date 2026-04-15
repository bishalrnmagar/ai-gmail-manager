import os
import re
import argparse
from collections import defaultdict

import numpy as np
import ollama
from sklearn.cluster import HDBSCAN
from tqdm import tqdm

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ['https://www.googleapis.com/auth/gmail.modify']

EMBED_MODEL = 'nomic-embed-text'
LLM_MODEL = 'llama3.2:3b'

# ── Known Senders ───────────────────────────────────────────
# Emails from these domains get their own label directly, no ML needed.
# Add or remove entries to match the services you use.

KNOWN_SENDERS = {
    # Developer tools
    'github.com': 'GitHub',
    'gitlab.com': 'GitLab',
    'bitbucket.org': 'Bitbucket',
    'stackoverflow.com': 'Stack Overflow',
    'vercel.com': 'Vercel',
    'netlify.com': 'Netlify',
    'heroku.com': 'Heroku',
    'docker.com': 'Docker',
    'circleci.com': 'CircleCI',
    'travis-ci.com': 'Travis CI',
    # Social
    'reddit.com': 'Reddit',
    'redditmail.com': 'Reddit',
    'linkedin.com': 'LinkedIn',
    'facebookmail.com': 'Facebook',
    'facebook.com': 'Facebook',
    'twitter.com': 'Twitter',
    'x.com': 'Twitter',
    'instagram.com': 'Instagram',
    'discord.com': 'Discord',
    'youtube.com': 'YouTube',
    'pinterest.com': 'Pinterest',
    'tiktok.com': 'TikTok',
    'medium.com': 'Medium',
    'substack.com': 'Substack',
    # Productivity
    'notion.so': 'Notion',
    'slack.com': 'Slack',
    'trello.com': 'Trello',
    'asana.com': 'Asana',
    'figma.com': 'Figma',
    'canva.com': 'Canva',
    'zoom.us': 'Zoom',
    # Cloud
    'amazon.com': 'Amazon',
    'amazonaws.com': 'AWS',
    'google.com': 'Google',
    'apple.com': 'Apple',
    'microsoft.com': 'Microsoft',
    # Shopping / delivery
    'shopify.com': 'Shopify',
    'paypal.com': 'PayPal',
    'stripe.com': 'Stripe',
}


# ── Gmail Auth ───────────────────────────────────────────────

def get_service():
    """Authenticate and return a Gmail API service instance."""
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)


def get_or_create_label(service, label_name, label_cache):
    """Get existing label ID or create a new one. Uses a cache to reduce API calls."""
    if label_name in label_cache:
        return label_cache[label_name]

    results = service.users().labels().list(userId='me').execute()
    for label in results.get('labels', []):
        label_cache[label['name'].lower()] = label['id']
        if label['name'].lower() == label_name.lower():
            label_cache[label_name] = label['id']
            return label['id']

    label_obj = {
        'name': label_name,
        'labelListVisibility': 'labelShow',
        'messageListVisibility': 'show',
    }
    created = service.users().labels().create(userId='me', body=label_obj).execute()
    label_cache[label_name] = created['id']
    return created['id']


# ── Fetch Emails ─────────────────────────────────────────────

def fetch_inbox_emails(service, max_results=500):
    """Fetch emails from inbox with relevant metadata headers."""
    emails = []
    page_token = None

    while len(emails) < max_results:
        batch_size = min(100, max_results - len(emails))
        results = service.users().messages().list(
            userId='me', q='label:INBOX',
            maxResults=batch_size, pageToken=page_token,
        ).execute()

        messages = results.get('messages', [])
        if not messages:
            break

        for msg_ref in tqdm(messages, desc="  Fetching emails", leave=False):
            msg = service.users().messages().get(
                userId='me', id=msg_ref['id'], format='metadata',
                metadataHeaders=['From', 'Subject', 'List-Unsubscribe'],
            ).execute()
            headers = {h['name']: h['value'] for h in msg['payload']['headers']}
            emails.append({
                'id': msg['id'],
                'from': headers.get('From', ''),
                'subject': headers.get('Subject', '(No Subject)'),
                'snippet': msg.get('snippet', ''),
            })

        page_token = results.get('nextPageToken')
        if not page_token:
            break

    print(f"  Fetched {len(emails)} emails from inbox.")
    return emails


def extract_domain(sender):
    """Extract domain from a From header like 'Name <user@example.com>'."""
    match = re.search(r'@([\w.-]+)', sender)
    return match.group(1).lower() if match else ''


def extract_sender_name(sender):
    """Extract display name or email prefix from a From header."""
    match = re.match(r'"?([^"<]+)"?\s*<', sender)
    if match:
        return match.group(1).strip()
    return sender.split('@')[0]


# ── Known Sender Routing ────────────────────────────────────

def match_known_sender(email):
    """Check if an email's sender domain matches a known service.

    Returns the label name if matched, None otherwise.
    Checks the full domain first, then the parent domain
    (e.g. 'mail.github.com' -> 'github.com').
    """
    domain = extract_domain(email['from'])
    if not domain:
        return None

    # Exact match
    if domain in KNOWN_SENDERS:
        return KNOWN_SENDERS[domain]

    # Try parent domain (e.g. notifications.github.com -> github.com)
    parts = domain.split('.')
    if len(parts) > 2:
        parent = '.'.join(parts[-2:])
        if parent in KNOWN_SENDERS:
            return KNOWN_SENDERS[parent]

    return None


# ── Ollama Embeddings ────────────────────────────────────────

def email_to_text(email):
    """Combine email fields into a single string for embedding."""
    sender = extract_sender_name(email['from'])
    return f"From: {sender}\nSubject: {email['subject']}\n{email['snippet']}"


def embed_emails(emails, model=EMBED_MODEL):
    """Generate embeddings for all emails using Ollama."""
    texts = [email_to_text(e) for e in emails]

    print(f"  Generating embeddings with {model}...")
    response = ollama.embed(model=model, input=texts)
    embeddings = np.array(response.embeddings)
    print(f"  Got {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}.")
    return embeddings


# ── Clustering ───────────────────────────────────────────────

def cluster_coherence(embeddings, indices):
    """Compute the mean pairwise cosine similarity within a cluster.

    Returns a value between 0 (unrelated) and 1 (identical).
    """
    vecs = embeddings[indices]
    # Normalize for cosine similarity
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normed = vecs / norms
    sim_matrix = normed @ normed.T
    # Mean of upper triangle (excluding diagonal)
    n = len(indices)
    if n < 2:
        return 1.0
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return float(sim_matrix[mask].mean())


def cluster_emails(embeddings, min_cluster_size=3, min_samples=2,
                   coherence_threshold=0.5):
    """Cluster email embeddings using HDBSCAN with coherence filtering.

    Clusters whose mean internal cosine similarity falls below
    coherence_threshold are dissolved (members become noise).
    Returns an array of cluster labels (-1 = noise / unclustered).
    """
    print(f"  Clustering {len(embeddings)} emails...")
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='cosine',
    )
    labels = clusterer.fit_predict(embeddings)

    # Dissolve low-coherence clusters
    cluster_ids = set(labels) - {-1}
    dissolved = 0
    for cid in list(cluster_ids):
        indices = np.where(labels == cid)[0]
        score = cluster_coherence(embeddings, indices)
        if score < coherence_threshold:
            labels[indices] = -1
            dissolved += 1

    n_clusters = len(set(labels) - {-1})
    n_noise = (labels == -1).sum()
    print(f"  Found {n_clusters} clusters ({dissolved} weak clusters dissolved), "
          f"{n_noise} unclustered emails.")
    return labels


# ── Cluster Naming via LLM ───────────────────────────────────

def name_cluster(emails, model=LLM_MODEL):
    """Ask the LLM to produce a short label for a group of similar emails."""
    sample = emails[:8]
    lines = []
    for e in sample:
        sender = extract_sender_name(e['from'])
        lines.append(f"- From: {sender} | Subject: {e['subject']}")
    email_list = "\n".join(lines)

    prompt = (
        "Below are emails from one cluster. Give me a short, descriptive Gmail label "
        "name (2-4 words, no special characters) that captures what these emails have "
        "in common. Reply with ONLY the label name, nothing else.\n\n"
        f"{email_list}"
    )

    response = ollama.chat(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
    )
    raw = response.message.content.strip().strip('"').strip("'")
    clean = re.sub(r'[^\w\s-]', '', raw)[:50].strip()
    return clean or 'Misc'


def name_all_clusters(cluster_map, model=LLM_MODEL):
    """Generate human-readable names for each cluster using the LLM."""
    print(f"  Naming {len(cluster_map)} clusters with {model}...")
    named = {}
    seen_names = set()

    for cluster_id, emails in tqdm(cluster_map.items(), desc="  Naming clusters", leave=False):
        name = name_cluster(emails, model)
        original = name
        counter = 2
        while name in seen_names:
            name = f"{original} {counter}"
            counter += 1
        seen_names.add(name)
        named[name] = emails
        tqdm.write(f"    Cluster {cluster_id} ({len(emails)} emails) -> {name}")

    return named


# ── Orchestration ────────────────────────────────────────────

def build_plan(emails, embed_model=EMBED_MODEL, llm_model=LLM_MODEL,
               min_cluster_size=3, coherence_threshold=0.5):
    """Two-pass pipeline:
    1. Route known senders to dedicated labels.
    2. Run remaining emails through embed -> cluster -> name.
    """
    known_plan = defaultdict(list)
    remaining = []

    # Pass 1: known sender routing
    for email in emails:
        label = match_known_sender(email)
        if label:
            known_plan[label].append(email)
        else:
            remaining.append(email)

    known_count = sum(len(v) for v in known_plan.values())
    print(f"  Routed {known_count} emails to {len(known_plan)} known labels.")
    print(f"  {len(remaining)} emails remaining for ML clustering.")

    # Pass 2: ML clustering on the rest
    ml_plan = {}
    unclustered = []

    if remaining:
        embeddings = embed_emails(remaining, model=embed_model)
        labels = cluster_emails(embeddings, min_cluster_size=min_cluster_size,
                                coherence_threshold=coherence_threshold)

        cluster_map = defaultdict(list)
        for email, label in zip(remaining, labels):
            if label == -1:
                unclustered.append(email)
            else:
                cluster_map[label].append(email)

        if cluster_map:
            ml_plan = name_all_clusters(cluster_map, model=llm_model)
    else:
        unclustered = []

    # Merge both plans
    plan = dict(known_plan)
    plan.update(ml_plan)
    return plan, unclustered


def print_plan(plan, unclustered, total):
    """Print a human-readable summary of the organization plan."""
    total_moved = 0
    print("\n" + "=" * 60)
    print("  ORGANIZATION PLAN")
    print("=" * 60)

    for label, emails in sorted(plan.items(), key=lambda x: -len(x[1])):
        print(f"\n  [{label}] — {len(emails)} emails")
        for email in emails[:5]:
            sender = extract_sender_name(email['from'])
            subj = email['subject']
            if len(subj) > 55:
                subj = subj[:55] + '...'
            print(f"    - {sender}: {subj}")
        if len(emails) > 5:
            print(f"    ... and {len(emails) - 5} more")
        total_moved += len(emails)

    print(f"\n{'=' * 60}")
    print(f"  {total_moved} emails to organize | {len(unclustered)} staying in inbox")
    print(f"{'=' * 60}")
    return total_moved


def apply_plan(service, plan):
    """Create labels and move emails out of inbox."""
    label_cache = {}
    moved = 0
    errors = 0

    total = sum(len(emails) for emails in plan.values())
    with tqdm(total=total, desc="  Applying labels") as pbar:
        for label_name, emails in plan.items():
            label_id = get_or_create_label(service, label_name, label_cache)
            for email in emails:
                try:
                    service.users().messages().modify(
                        userId='me', id=email['id'],
                        body={'addLabelIds': [label_id], 'removeLabelIds': ['INBOX']},
                    ).execute()
                    moved += 1
                except Exception as e:
                    errors += 1
                    tqdm.write(f"  Failed: {email['subject'][:40]} — {e}")
                pbar.update(1)

    if errors:
        print(f"\nDone! Moved {moved} emails. {errors} errors.")
    else:
        print(f"\nDone! Moved {moved} emails.")


# ── CLI ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Organize your cluttered Gmail inbox using local ML (Ollama)')
    parser.add_argument('--apply', action='store_true',
                        help='Apply changes (default is dry-run preview)')
    parser.add_argument('--max', type=int, default=500,
                        help='Max emails to process (default: 500)')
    parser.add_argument('--min-cluster', type=int, default=3,
                        help='Minimum emails to form a cluster (default: 3)')
    parser.add_argument('--coherence', type=float, default=0.5,
                        help='Min cosine similarity within a cluster, 0-1 (default: 0.5)')
    parser.add_argument('--embed-model', default=EMBED_MODEL,
                        help=f'Ollama embedding model (default: {EMBED_MODEL})')
    parser.add_argument('--llm-model', default=LLM_MODEL,
                        help=f'Ollama LLM for naming clusters (default: {LLM_MODEL})')
    args = parser.parse_args()

    service = get_service()
    emails = fetch_inbox_emails(service, max_results=args.max)

    if not emails:
        print("Inbox is clean! Nothing to organize.")
        return

    plan, unclustered = build_plan(
        emails,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        min_cluster_size=args.min_cluster,
        coherence_threshold=args.coherence,
    )

    if not plan:
        print("No clusters found — your inbox might already be well organized,")
        print("or try lowering --min-cluster.")
        return

    print_plan(plan, unclustered, len(emails))

    if not args.apply:
        print("\n  This was a DRY RUN. No changes were made.")
        print("  Run with --apply to organize your inbox.\n")
        return

    confirm = input("\nApply these changes? (y/N): ").strip().lower()
    if confirm != 'y':
        print("Aborted.")
        return

    apply_plan(service, plan)


if __name__ == '__main__':
    main()

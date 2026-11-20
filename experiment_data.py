"""Pinned WikiText-2 article sampling; one prefix pair per document."""
import hashlib
import json
from pathlib import Path
import random
import re

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

REPO = 'Salesforce/wikitext'
FILE = 'wikitext-2-raw-v1/train-00000-of-00001.parquet'


def prepare(tokenizer, output, seed=20261119):
    output = Path(output)
    if output.exists():
        return json.loads(output.read_text())
    revision = HfApi().dataset_info(REPO).sha
    source = hf_hub_download(REPO, FILE, repo_type='dataset', revision=revision)
    lines = pq.read_table(source, columns=['text'])['text'].to_pylist()
    docs, title, body = [], None, []
    def commit():
        if title and body:
            text = '\n'.join(body).strip()
            ids = tokenizer.encode(text)
            if len(ids) >= 512:
                docs.append(dict(id=hashlib.sha256(title.encode()).hexdigest()[:20],
                                 title=title, tokens=ids[:256]))
    for line in lines:
        if re.fullmatch(r' = [^=\n]+ = \s*', line):
            commit()
            title, body = line.strip(), []
        elif title:
            body.append(line)
    commit()
    docs = list({d['id']: d for d in docs}.values())
    random.Random(seed).shuffle(docs)
    payload = dict(repo=REPO, file=FILE, revision=revision, seed=seed,
                   license='CC-BY-SA-3.0 / GFDL; see dataset card', documents=docs)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n')
    return payload

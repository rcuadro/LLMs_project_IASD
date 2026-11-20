"""Reconstruct articles and freeze distinct tokenized phase manifests."""
import re
import random
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from .config import digest, seed


def prepare(c, tokenizer):
    spec=c['data']; result={}; seen=set()
    for phase in ['pilot','calibration','evaluation']:
        split=spec[phase+'_split']
        path=hf_hub_download(spec['id'], f"{spec['subset']}/{split}-00000-of-00001.parquet",
                             repo_type='dataset', revision=spec['revision'])
        lines=pq.read_table(path,columns=['text'])['text'].to_pylist()
        articles=[]; title=None; body=[]
        def commit():
            if not title or not body: return
            text='\n'.join(body).strip(); identity=digest(' '.join(text.split()))
            tokens=tokenizer.encode(text)
            if len(tokens)>=c['decoding']['prompt_tokens'] and identity not in seen:
                seen.add(identity)
                articles.append(dict(id=identity, title=title, split=split, tokens=tokens[:c['decoding']['prompt_tokens']]))
        for line in lines:
            if re.fullmatch(r' = [^=\n]+ = \s*',line):
                commit(); title=line.strip(); body=[]
            elif title: body.append(line)
        commit()
        random.Random(seed(c['experiment']['master_seed'],'corpus',phase)).shuffle(articles)
        n=spec[phase+'_articles']
        if len(articles)<n: raise ValueError(f'Only {len(articles)} distinct eligible articles in {split}; requested {n}')
        result[phase]=articles[:n]
    result['tokenizer_fingerprint']=digest(tokenizer.backend_tokenizer.to_str())
    return result

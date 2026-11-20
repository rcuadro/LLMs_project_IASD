"""One resident target and draft; supported legacy tuple caches only."""
import json
import platform
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .decoding import Decoder


def load(c):
    r = c['runtime']
    device = torch.device(r['device'])
    if device.type not in ['cuda', 'cpu'] or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested device unavailable or unsupported; choose cpu or cuda')
    torch.set_num_threads(r['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = Decoder()
    d.device = device
    tokenizers = [AutoTokenizer.from_pretrained(c[k]['id'], revision=c[k]['revision'], trust_remote_code=False) for k in ['target','draft']]
    # Ignore display-only padding/truncation settings; compare actual tokenization.
    def identity(t):
        v = json.loads(t.backend_tokenizer.to_str())
        v.pop('padding', None); v.pop('truncation', None)
        return v, t.special_tokens_map, t.get_vocab()
    if identity(tokenizers[0]) != identity(tokenizers[1]):
        raise ValueError('Target and draft must have identical tokenization and token IDs')
    d.tokenizer = tokenizers[0]
    for role in ['target','draft']:
        m = AutoModelForCausalLM.from_pretrained(c[role]['id'], revision=c[role]['revision'],
            torch_dtype=getattr(torch,r['dtype']), attn_implementation=r['attention_backend'], trust_remote_code=False).eval().to(device)
        if m.config.model_type not in ['gpt2','gpt_neox']:
            raise ValueError('Validated adapters currently support GPT-2 and Pythia only')
        setattr(d, role, m)
    if d.target.config.vocab_size != d.draft.config.vocab_size:
        raise ValueError('Different model output vocabularies')
    limit=min(d.target.config.max_position_embeddings,d.draft.config.max_position_embeddings)
    if c['decoding']['prompt_tokens']+max(9,c['decoding']['new_tokens'])>limit:
        raise ValueError('Prompt plus generation/validation exceeds model context window')
    return d


def environment(d):
    import transformers
    return dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                device=str(d.device), gpu=torch.cuda.get_device_name(d.device) if d.device.type=='cuda' else None,
                threads=torch.get_num_threads())


@torch.inference_mode()
def validate_models(d, c):
    ids = torch.tensor([d.tokenizer.encode('The history of artificial intelligence began')], device=d.device)
    errors=[]
    for model in [d.target,d.draft]:
        out=model(ids, use_cache=True)
        if not isinstance(out.past_key_values, tuple): raise ValueError('Unsupported cache layout')
        for i in range(ids.shape[1]):
            one=model(ids[:,:i+1]).logits[0,-1].float().softmax(-1)
            errors.append(float((one-out.logits[0,i].float().softmax(-1)).abs().max()))
    tolerance=.005 if c['runtime']['dtype']=='float16' else 5e-5
    if max(errors)>tolerance: raise ValueError(f'Block alignment error {max(errors)} > {tolerance}')
    for g in c['decoding']['gammas']:
        result=d.generate(ids[0].tolist(), 9, g, draft_temperature=.75, stop_on_eos=False)
        assert len(result.token_ids)==9
    return dict(max_probability_error=max(errors), tolerance=tolerance)

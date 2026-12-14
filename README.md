# Speculative Decoding with Transformers

IASD Large Language Models course project. We implement Algorithm 1 from
[Leviathan, Kalman and Matias (ICML 2023)](resources/2211.17192v2.pdf) and compare
speculative decoding with cached autoregressive decoding on an RTX 2060 at
batch size 1.

[Project report](report/main.pdf) · [Presentation](slides/main.pdf)

## Experiments

**Draft temperature.** We vary the draft temperature and proposal length for
GPT-2 Large and DistilGPT2 on WikiText-2. The configuration selected on
validation reached a 1.35× speedup on held-out articles with the default draft
temperature and two proposals per block.
[Results and configuration](runs/gpt2/)

**Training corpus.** We pair DataDecide targets and drafts trained on Dolma
or C4 and vary the draft size and proposal length. Sharing a corpus helped
relative to crossed pairs, especially on Python and at longer proposal
lengths. The best configuration averaged 0.97× over cached autoregressive
decoding across the three test domains.
[Results and configuration](runs/multidomain-20261208T012213224881Z-0d2152/)

## Code and reproduction

- [`specdecode/`](specdecode/) contains speculative sampling, KV-cache handling
  and the temperature experiment.
- [`experiments/multidomain/`](experiments/multidomain/) contains the
  training-corpus experiment.
- [`runs/`](runs/) contains saved configurations, raw measurements and summaries.

Use Python 3.10+ and install a PyTorch build for your device in a virtual
environment. Then, from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py --help
```

To launch a new benchmark using the saved configurations:

```bash
python run_experiments.py --experiment temperature --force
python scripts/setup_datadecide_env.py
python run_experiments.py --experiment multidomain --force
```

The setup script creates a separate DataDecide environment. The default
benchmarks use CUDA, and `--force` writes a new run directory.

"""Normalized proposal distributions and exact residual correction."""
import torch

def probabilities(logits, temperature=1.0):
    if temperature < 0 or not torch.isfinite(torch.tensor(temperature)):
        raise ValueError('temperature must be finite and >= 0')
    logits = logits.float()
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
    return (logits / temperature).softmax(-1)


def residual(p, q):
    r = (p - q).clamp_min(0)
    mass = r.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise ArithmeticError('Rejected proposal has no residual probability mass')
    return r / mass


def sample(p, generator):
    return int(torch.multinomial(p, 1, generator=generator).item())


def validate_sampling(draws=30000):
    """Exact finite probability accounting plus Monte Carlo rejection sampling."""
    gen = torch.Generator().manual_seed(123)
    fixtures = [([.5, .3, .2], [.6, .1, .3]), ([1., 0., 0.], [0., 1., 0.]),
                ([.5, .5, 0.], [.5, .5, 0.]), ([.2, .3, .5], [0., .6, .4])]
    errors = []
    for pv, qv in fixtures:
        p, q = torch.tensor(pv, dtype=torch.float64), torch.tensor(qv, dtype=torch.float64)
        overlap = torch.minimum(p, q)
        mass = (p - overlap).sum()
        exact = overlap + (mass * residual(p, q) if mass > 0 else 0)
        torch.testing.assert_close(exact, p)
        x = torch.multinomial(q, draws, replacement=True, generator=gen)
        keep = torch.rand(draws, generator=gen) < (p[x] / q[x]).clamp(max=1)
        n = int((~keep).sum())
        if n:
            x[~keep] = torch.multinomial(residual(p, q), n, replacement=True, generator=gen)
        error = float((torch.bincount(x, minlength=3) / draws - p).abs().max())
        assert error < .02, error
        errors.append(error)
    return dict(exact_fixtures=len(fixtures), max_empirical_error=max(errors), draws=draws)



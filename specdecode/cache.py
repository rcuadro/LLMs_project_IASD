"""Legacy causal-LM KV caches: sequence axis is the penultimate axis."""
def cache_length(cache):
    return 0 if cache is None else cache[0][0].shape[-2]


def crop(cache, length):
    if cache is None:
        return None
    return tuple(tuple(t[..., :length, :] for t in layer) for layer in cache)



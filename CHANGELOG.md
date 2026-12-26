# Changelog

## 0.2.0

- Hybrid eviction: priority now decides first. Before, an entry a few minutes old was evicted ahead of newer entries of lower priority.
- `trim_to` trims to the target asked for and cannot overflow.
- An infinite `chars_per_token` no longer counts every entry as 0 tokens; a NaN decay means no decay.
- `utilization` is not 0 for content in a context of size 0.
- README and documentation say what the policies do; unmeasured speed figures removed.

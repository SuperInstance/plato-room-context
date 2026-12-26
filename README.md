# plato-room-context

Room state tracking with context signals: a list of context entries held to a token budget.

Tokens are estimated from the number of characters. When entries other than system prompts pass the budget, they are evicted by the chosen policy. System prompts are never evicted, so system prompts alone, or `min_entries`, can leave the total above the limit; `token_usage()` shows it.

The default `Hybrid` policy evicts the lowest priority first (the largest number), then by importance and age. `LRU` and `SlidingWindow` behave as `FIFO`.

## Install

```bash
cargo add plato-room-context
```

## Use

```rust
use plato_room_context::{ContextConfig, RoomContext};

let mut context = RoomContext::new(ContextConfig::default());
context.add_system("You are helpful.");
context.add_user("m1", "Hello");
assert_eq!(context.len(), 2);
println!("{}", context.format());
```

This repository also holds a Python version under `src/plato_room_context`. It is separate code and does not have the fixes of Rust 0.2.0.

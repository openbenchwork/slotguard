# Swap example

`encoder.layer1` and `encoder.layer2` are identically shaped, same-shaped
parameters were reordered, and the optimizer was rebuilt from the reordered
parameter list. Both groups (4 weight-decay group, 4 no-decay group) move
state slots.

```bash
uv run slotguard compare examples/swap/saved.json examples/swap/proposed.json
uv run slotguard plan examples/swap/saved.json examples/swap/proposed.json --json-out /tmp/plan.json
```

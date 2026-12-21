# yanju

Python bindings of the [YAnJu](https://github.com/johnaoga/rust-cp-platform) constraint
programming solver (Yet ANother JUstified): build a model in Python, solve it on the
native Rust backend, read solutions, the objective and statistics.

```python
import yanju

n = 8
m = yanju.Model()
q = m.int_vars(n, 0, n - 1, prefix="q")
m.all_different(q)
for i in range(n):
    for j in range(i + 1, n):
        m.not_equal(q[i], q[j], j - i)
        m.not_equal(q[i], q[j], i - j)

print(m.solve().values)                  # one placement
print(len(m.solve_all()))                # 92
```

- 28 constraint kinds (`yanju.KINDS`), one typed helper per kind, plus the generic `Model.add`.
- `minimize` / `maximize`, `solve`, `solve_all`, time and node limits, resource `limits`.
- The GIL is released during a search; Ctrl-C (`KeyboardInterrupt`) stops it.
- Models round-trip through the JSON of the YAnJu web UI (`to_json` / `Model.from_json`).
- One abi3 wheel per platform covers CPython 3.10 and later.

Licence: MIT OR Apache-2.0. User guide: `docs/user/python.md` in the repository.

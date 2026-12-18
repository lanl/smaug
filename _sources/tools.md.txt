# Simulation Tools

:::{note}
**Placeholder.** The `smaug.tools` package contains simulation-specific tool
implementations. The public package ships the toy Branin toolset
(`smaug.tools.toy.branin`) as a reference. Detailed reference documentation
for tools has not been written yet.
:::

The `smaug.tools` package holds pluggable integrations for individual simulation
codes. Each integration provides `@tool`-decorated callables that satisfy the
standardized argument contract described in {doc}`tool_interface`, and is wired
into a run through a toolpack (see {doc}`toolpack`).

For now, refer to:

- {doc}`tool_interface` -- the argument contract every tool must follow;
- {doc}`toolpack` -- how tools are declared and validated; and
- {doc}`examples` -- concrete toolpacks referencing the shipped tool modules
  (e.g. `smaug.tools.toy.branin`).

Full per-tool documentation will be added in a future revision.

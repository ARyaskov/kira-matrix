# Memory management

Data readers check declared lengths against configurable record and segment limits. NPZ has additional archive byte and expansion limits. SpGEMM and SVD have operation-specific workspace budgets. A memory mapping can still contribute to process RSS and OS page cache. Dense panels and output buffers need explicit budget.

The project does not automatically derive memory limits from cgroups or available RAM. Some in-memory routines retain temporary coordinate or sort buffers in addition to the output. The configured counts are logical controls, not process RSS ceilings.

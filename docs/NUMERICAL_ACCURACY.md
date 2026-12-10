# Numerical accuracy

Finite floats are required. Sum, matrix product and moment traversal is deterministic for a fixed physical orientation. Reorientation can change floating reduction order. SIMD SpMM performs separate multiply and add, with no required FMA. Transcendental functions and projected decompositions are not guaranteed bitwise equal across architectures.

Axis variance uses Welford updates and a single merge with implicit zeros. Degrees of freedom are explicit. Empty axes or insufficient observations produce undefined optional results. Exact integer checks precede float conversions when required. See [decomposition residuals](PCA_SVD_LSI.md) for numerical accuracy evidence.

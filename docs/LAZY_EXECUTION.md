# Lazy execution

Matrix operators preserve sparse inputs until a multiplication requests an output panel. Centering is a rank-one correction and scaling is a coordinatewise multiplication of the compatible panel. Their adjoint implementations use the same mathematical operators.

The CLI `run` combines value-only transforms into one traversal and one output allocation. `explain` lists that plan and its output dtype. Global reuse across operations, asynchronous scheduling and adaptive fusion are open.

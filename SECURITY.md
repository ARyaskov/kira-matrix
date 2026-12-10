# Security

Report suspected vulnerabilities through private security reporting on the repository if enabled. Avoid including secrets, private input data or personal information in diagnostic examples.

The normal security workflow checks the exact lockfile with RustSec through both cargo-audit and cargo-deny, enforces dependency source and license policy, and gates asset and crate publication. It refreshes advisory data. Native HDF5 is optional. The exact sparse H5AD reader accepts only built-in shuffle, Fletcher32 and DEFLATE filters.

The Rust SIMD unsafe blocks operate only after context-specific feature detection. Each reads and writes a complete in-bounds segment over separate input and output buffers. The two kernels use instructions requiring AVX2 or Advanced SIMD, respectively. Mapping and atomic cache writes use upstream facilities. Keep mapped KIRA files immutable for the lifetime of a view.

Sparse and archived input lengths, offsets and indexes are validated. NPZ reads cap compressed and uncompressed sizes, check storage categories, and reject object arrays. Parsed records are never treated as executable code. CLI matrix outputs are staged in the destination directory before publication.

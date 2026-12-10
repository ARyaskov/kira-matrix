# Hardware

The numerical kernel baseline is x86_64 with AVX2 and operating-system AVX state, or AArch64 with Advanced SIMD. Apple M1 meets the AArch64 requirement. Runtime feature detection occurs before reaching the optimized kernel. There are no global target-feature flags, and redistributable binaries can report unsupported hardware.

A supported workstation has at least 4 GiB of physical RAM. User limits are managed workspace limits, not process-wide RSS ceilings. Use the independent input and output limits to constrain expensive operations. The 32 GiB workstation target is represented by the measured Intel Core i7-12700 host. No native AArch64 runtime measurement is included in the local record.

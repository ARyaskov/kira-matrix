# Compression

The project consumes DEFLATE ZIP members in SciPy NPZ and reads supported built-in compressed datasets through HDF5. NPZ writers currently emit stored members to limit CPU and buffer cost. The reader caps uncompressed bytes and expansion ratios before decoding.

No project-specific compressed matrix format is defined. Workload-specific sparse compression and random access measurements are open.

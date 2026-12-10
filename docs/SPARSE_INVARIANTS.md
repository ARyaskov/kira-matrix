# Sparse invariants

Compressed buffers have strictly increasing in-bounds minor indexes per segment. Offsets begin at zero, are monotone and end at the logical entry count. Shape and bounds are validated before any public indexing. Stored values are finite and optional zeros are permitted. Untrusted files cannot bypass these checks through release builds.

Duplicate policy applies when importing COO coordinates or noncanonical supported NPZ arrays. Borrowing and ordinary compressed constructors require already canonical arrays.

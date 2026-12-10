# Matrix orientation

Layout and axis meaning are independent. `to_layout` changes only compressed storage. `transpose` swaps the mathematical dimensions and uses the opposite compressed interpretation over the original buffers.

KIRA count cache and kira-scio store genes or features on rows and cells on columns. 10x MEX uses features by barcodes. AnnData sparse X uses observations by variables, and raw/X can have a different variable axis. Numeric matrix formats carry no biological role labels. PCA and LSI take an explicit `--observations columns` when observations are stored on columns.

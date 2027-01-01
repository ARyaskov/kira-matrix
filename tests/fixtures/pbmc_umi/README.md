# PBMC 1k v3 MEX

Source data from [10x Genomics PBMC 1k v3](https://www.10xgenomics.com/datasets/1-k-pbm-cs-from-a-healthy-donor-v-3-chemistry-3-standard-3-0-0)
are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The table contains 98 molecules supported by 352 reads from two cells in
`molecule_info.h5`. We selected four genes, labeled the sample and library
`s` and `l`, and ran `kira-umi 0.1.0 count-tab --method unique` on corrected
UMIs. The saved MEX was produced with `kira-umi matrix` and decompressed.

The expected counts come from the original 10x filtered matrix keyed by
gene ID and barcode. The two cell totals for these genes are 76 and 22.
TRAV1-2 is absent in both cells and must remain on the feature axis.

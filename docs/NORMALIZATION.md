# Normalization

Row normalization multiplies each observed nonnegative value by the target total divided by its row sum. Zero rows stay zero. Native TF-IDF uses `scale * (x / row_sum) * (1 + ln((1 + n_rows) / (1 + document_frequency)))`, with mathematical nonzeros defining document frequency.

Log1p uses natural logarithms and requires values greater than -1. Square root requires nonnegative inputs. Zero-preserving transforms can be fused in a single traversal. Lazy scaling and centering compose through the numerical operator API.

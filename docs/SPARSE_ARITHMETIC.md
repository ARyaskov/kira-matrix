# Sparse arithmetic

Addition and subtraction visit the union of sorted coordinates. Elementwise multiply uses their intersection. Products and sums are checked in the widened dtype. Unsigned subtraction underflow is an explicit error. Elementwise multiply and sparse matrix multiplication have distinct CLI commands.

Sparse transforms reject a parameter range that maps mathematical zero to nonzero. Full dense centering is available only through a lazy numerical operator.

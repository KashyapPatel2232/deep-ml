def compressed_col_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix into its Compressed Column Sparse (CSC) representation.

    :param dense_matrix: List of lists representing the dense matrix
    :return: Tuple of (values, row indices, column pointer)
    """
    if not dense_matrix or not dense_matrix[0]:
        return [], [], [0]

    num_rows = len(dense_matrix)
    num_cols = len(dense_matrix[0])

    values = []
    row_indices = []
    col_pointer = [0]

    for c in range(num_cols):
        for r in range(num_rows):
            val = dense_matrix[r][c]
            if val != 0:
                values.append(val)
                row_indices.append(r)
        col_pointer.append(len(values))

    return values, row_indices, col_pointer
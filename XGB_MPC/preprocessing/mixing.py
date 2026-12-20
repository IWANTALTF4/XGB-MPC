from dataclasses import dataclass
import numpy as np
from .randomness import permutation


def checked_permutation(values, size):
    values = np.asarray(values)
    if (
        values.shape != (size,)
        or not np.issubdtype(values.dtype, np.integer)
        or not np.array_equal(np.sort(values), np.arange(size))
    ):
        raise ValueError("Invalid mixing permutation")
    return values.astype(np.int64)


@dataclass
class OwnerMixing:
    rows: tuple
    server_columns: tuple
    active_columns: np.ndarray

    @classmethod
    def generate(cls, sample_count, bucket_count, server_columns=None):
        if server_columns is None:
            server_columns = (permutation(bucket_count), permutation(bucket_count))
        if len(server_columns) != 2:
            raise ValueError("Two server column spaces required")
        columns = tuple(checked_permutation(p, bucket_count) for p in server_columns)
        return cls(
            (permutation(sample_count), permutation(sample_count)),
            columns,
            permutation(bucket_count),
        )

    def to_server(self, values, helper):
        return values[:, self.rows[helper], :][:, :, self.server_columns[helper]]

    def to_active(self, values):
        return values[:, :, self.active_columns]

    def alignment(self, helper):

        return np.argsort(self.active_columns)[self.server_columns[helper]]


def mixing_metadata():
    return dict(
        index_vector_generator="active",
        index_matrix_generator="feature owner",
        row_spaces_per_owner=2,
        column_spaces_per_owner=3,
        matrix_type="permutation matrices; general invertible matrices unsupported",
        server_columns="two independent spaces per owner; separate Q inverses at active",
        ciphertext_layout="owner ciphertexts embedded in global SIMD rows before active aggregation",
        active_columns="independent owner-local third space; M alignment sent only to helpers",
        limitation="permutation mixing is not a full joint-view security proof",
    )

import numpy as np
from .randomness import random_bits, random_below, SYSTEM_RANDOM
from sklearn.model_selection import train_test_split as sklearn_train_test_split
from sklearn.preprocessing import StandardScaler


def read_file(filename):


    import pandas as pd

    print(f"正在读取文件: {filename}")

    if "bank-full" in filename:
        print("检测到 'bank-full.csv'，正在加载...")
        df = pd.read_csv(filename, sep=";", header=0)
        print(f"数据形状: {df.shape}")

        non_numeric_cols = df.select_dtypes(exclude=["number"]).columns
        print(f"需要编码的非数字列: {list(non_numeric_cols)}")
        for col in non_numeric_cols:
            if col == "y":
                df[col] = df[col].map({"no": 0, "yes": 1})
            else:
                df[col], _ = pd.factorize(df[col])
        print("所有列编码完成。")
        matrix = df.to_numpy(dtype=np.float32)

    elif "default of credit card clients" in filename:
        print("检测到 'default of credit card clients.csv'...")
        df = pd.read_csv(filename, header=0)
        if "ID" in df.columns:
            df = df.drop(columns=["ID"])
        else:
            df = df.iloc[:, 1:]
        matrix = df.to_numpy(dtype=np.float32)

    else:
        print(f"使用默认设置读取: {filename}")
        df = pd.read_csv(filename, header=0)
        non_numeric_cols = df.select_dtypes(exclude=["number"]).columns
        for col in non_numeric_cols:
            print(f"警告: 默认模式发现非数字列 '{col}'，正在强行编码...")
            df[col], _ = pd.factorize(df[col])
        matrix = df.to_numpy(dtype=np.float32)

    return matrix


def train_test_split(matrix, train_ratio=0.8):

    X = matrix[:, :-1]
    y = matrix[:, -1]
    X_train, X_test, y_train, y_test = sklearn_train_test_split(
        X, y, test_size=1 - train_ratio, random_state=12
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("特征已标准化。")
    return X_train_scaled, X_test_scaled, y_train, y_test


def bucketing(X_train, bucket_num):


    n_samples, n_features = X_train.shape
    buckets = np.zeros((n_features, n_samples, bucket_num), dtype=np.uint8)
    thresholds = np.empty((n_features, bucket_num))
    quantiles = np.arange(1, bucket_num) / bucket_num
    for feature in range(n_features):
        cuts = np.quantile(X_train[:, feature], quantiles)
        assignments = np.searchsorted(cuts, X_train[:, feature], side="right")
        buckets[feature, np.arange(n_samples), assignments] = 1
        thresholds[feature, :-1] = cuts
        thresholds[feature, -1] = np.inf
    bucket_a = random_bits(buckets.shape)
    return buckets, bucket_a, buckets ^ bucket_a, thresholds


def prepare_dataset(filename, bucket_num, train_ratio=0.8):

    matrix = read_file(filename)
    X_train, X_test, y_train, y_test = train_test_split(matrix, train_ratio)
    bucket, bucket_a, bucket_s, split_values_map = bucketing(X_train, bucket_num)
    return (
        bucket,
        bucket_a,
        bucket_s,
        split_values_map,
        X_train,
        y_train,
        X_test,
        y_test,
    )


def generate_random_indices(num_samples, num_buckets, seed=None):

    if seed is None:
        random_cols = [SYSTEM_RANDOM.randrange(num_buckets) for _ in range(num_samples)]
    else:
        random_cols = np.random.RandomState(seed).randint(
            0, num_buckets, size=num_samples
        )
    return [(row_idx, random_cols[row_idx]) for row_idx in range(num_samples)]


_INDEX_ROW_BATCH = 32768


def index_generator(bucket_s, bucket, target_indices, seed=None):


    bucket, bucket_s = np.asarray(bucket), np.asarray(bucket_s)
    if bucket.ndim != 3 or bucket_s.shape != bucket.shape:
        raise ValueError("bucket and bucket_s must share (feature, sample, bucket) shape")
    n_features, n_samples, n_buckets = bucket.shape
    if not 2 <= n_buckets <= np.iinfo(np.int32).max:
        raise ValueError("at least two buckets and int32-compatible indices required")
    targets = np.asarray(target_indices)
    if n_samples == 0 and targets.size == 0:
        targets = np.empty((0, 2), dtype=np.int64)
    if (targets.shape != (n_samples, 2) or targets.dtype.kind not in "iu"
            or not np.array_equal(targets[:, 0], np.arange(n_samples))
            or np.any(targets[:, 1] < 0) or np.any(targets[:, 1] >= n_buckets)):
        raise ValueError("target_indices must contain ordered (sample, special index) pairs")
    special = targets[:, 1].astype(np.int64, copy=False)
    rng = np.random.default_rng(seed) if seed is not None else None

    def below(high, count):
        if rng is not None:
            return rng.integers(0, high, size=count, dtype=np.int64)
        return random_below(high, count)

    result = np.empty(bucket.shape, dtype=np.int32)
    for feature in range(n_features):
        for start in range(0, n_samples, _INDEX_ROW_BATCH):
            stop = min(start + _INDEX_ROW_BATCH, n_samples)
            truth = bucket[feature, start:stop]
            shares = bucket_s[feature, start:stop]
            if (not np.all((truth == 0) | (truth == 1))
                    or not np.all(truth.sum(axis=1) == 1)
                    or not np.all((shares == 0) | (shares == 1))):
                raise ValueError("bucket must be one-hot and bucket_s must be binary")
            count = stop - start
            rows = np.arange(count)
            indices = result[feature, start:stop]
            indices[:] = np.arange(n_buckets, dtype=np.int32)
            for column in range(n_buckets - 1, 0, -1):
                chosen = below(column + 1, count)
                previous = indices[:, column].copy()
                indices[:, column] = indices[rows, chosen]
                indices[rows, chosen] = previous

            true_bucket = np.argmax(truth, axis=1)
            forced = shares[rows, true_bucket] == 1
            destination = true_bucket.copy()
            free_rows = np.flatnonzero(~forced)
            if free_rows.size:


                zero_positions = shares[free_rows] == 0
                ranks = below(zero_positions.sum(axis=1), len(free_rows))
                destination[free_rows] = np.argmax(
                    np.cumsum(zero_positions, axis=1) > ranks[:, None], axis=1
                )
            values = special[start:stop]
            source = np.argmax(indices == values[:, None], axis=1)
            indices[rows, source] = indices[rows, destination]
            indices[rows, destination] = values
    return result


def shuffle_rows(matrix, permutation_indices):

    if matrix.ndim not in [1, 2, 3]:
        raise ValueError("输入矩阵必须是一维、二维或三维的")
    if matrix.ndim == 3:
        return matrix[:, permutation_indices, :]
    if matrix.ndim == 2:
        return matrix[permutation_indices, :]
    return matrix[permutation_indices]


def shuffle_cols(matrix, permutation_seed):

    if matrix.ndim not in [2, 3]:
        raise ValueError("输入矩阵必须是二维或三维的")
    if matrix.ndim == 3:
        return matrix[:, :, permutation_seed]
    return matrix[:, permutation_seed]


def unshuffle_cols(shuffled_matrix, permutation_indices):

    unshuffle_indices = np.argsort(permutation_indices)
    if shuffled_matrix.ndim not in [2, 3]:
        raise ValueError("输入矩阵必须是二维或三维的")
    if shuffled_matrix.ndim == 3:
        return shuffled_matrix[:, :, unshuffle_indices]
    return shuffled_matrix[:, unshuffle_indices]


def unshuffle_list(shuffled_list, permutation_indices):


    n = len(shuffled_list)
    restored_list = [None] * n
    for i, original_idx in enumerate(permutation_indices):
        restored_list[original_idx] = shuffled_list[i]
    return restored_list

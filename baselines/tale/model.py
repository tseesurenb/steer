"""TALE: Temporal Linear Item-Item Model for Sequential Recommendation.

Reference: WSDM 2025
"""
import torch
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, eye as sparse_eye
from scipy.sparse.linalg import spsolve


class TALE:
    """TALE: Non-neural linear item-item model."""

    def __init__(self, num_items, args):
        self.num_items = num_items
        self.reg_weight = args.reg
        self.tau_train = args.tau_train
        self.tau_inf = args.tau_inf
        self.c = args.c
        self.beta = args.beta
        self.time_scale = 86400.0  # seconds per day
        self.item_similarity = None
        self.item_similarity_sparse = None

    def build_similarity_matrix(self, user_train, user_train_ts, item_popularity):
        """Build item-item similarity matrix from training data."""
        # TALE requires O(n^2) memory for item-item matrix - requires large memory for big catalogs
        MAX_ITEMS = 200000  # Increased for H200 (96GB)
        if self.num_items > MAX_ITEMS:
            print(f"TALE: ERROR - {self.num_items:,} items exceeds limit ({MAX_ITEMS:,})")
            print(f"TALE: Item-item models like TALE are not suitable for large item catalogs.")
            print(f"TALE: Consider using sequence models (SASRec, GRU4Rec) instead.")
            self.item_similarity_sparse = csr_matrix((self.num_items + 1, self.num_items + 1), dtype=np.float32)
            self._failed = True
            return

        self._failed = False
        print("TALE: Building item-item similarity matrix...")

        total_source_items = []
        total_target_items = []
        total_source_weights = []
        total_source_items_pop = []
        total_target_items_pop = []
        source_seq_idx = []
        target_idx = []
        idx_count = 0

        for user_id, items in user_train.items():
            timestamps = user_train_ts.get(user_id, list(range(len(items))))
            item_pop_seq = [item_popularity.get(item, 1) for item in items]

            for j in range(len(items) - 1):
                source_item_seq = items[:j+1]
                source_pop_seq = item_pop_seq[:j+1]
                source_time_seq = timestamps[:j+1]
                target_item = items[j+1]
                target_pop = item_pop_seq[j+1]
                target_time = timestamps[j+1]

                time_diff = np.abs(np.array(source_time_seq) - target_time) / self.time_scale

                total_source_weights.extend(time_diff)
                total_source_items_pop.extend(source_pop_seq)
                total_target_items_pop.append(target_pop)
                total_source_items.extend(source_item_seq)
                total_target_items.append(target_item)
                source_seq_idx.extend([idx_count] * (j + 1))
                target_idx.append(idx_count)
                idx_count += 1

        if idx_count == 0:
            self.item_similarity_sparse = csr_matrix((self.num_items + 1, self.num_items + 1), dtype=np.float32)
            return

        weights = np.exp(-np.array(total_source_weights) / self.tau_train)
        weights[weights < self.c] = self.c
        weights *= np.power(np.array(total_source_items_pop, dtype=np.float64), self.beta)
        target_pop_weights = np.power(np.array(total_target_items_pop, dtype=np.float64), self.beta)

        S = csr_matrix(coo_matrix((weights, (source_seq_idx, total_source_items)), shape=(idx_count, self.num_items + 1)))
        T = csr_matrix(coo_matrix((target_pop_weights, (target_idx, total_target_items)), shape=(idx_count, self.num_items + 1)))

        # Keep everything sparse
        G = S.T @ S  # sparse (num_items+1, num_items+1)
        K = S.T @ T  # sparse (num_items+1, num_items+1)
        n = G.shape[0]

        # A = G + reg * I (sparse)
        A = G + self.reg_weight * sparse_eye(n, format='csr')

        print(f"TALE: Solving sparse linear system ({n} x {n}), nnz(G)={G.nnz:,}, nnz(K)={K.nnz:,}")

        # Use LU factorization for fast solving - factorize once, solve many
        from scipy.sparse.linalg import splu

        K_csc = K.tocsc()
        non_zero_cols = np.unique(K_csc.indices)
        print(f"TALE: LU factorizing A matrix...")

        try:
            lu = splu(A.tocsc())
            print(f"TALE: LU factorization complete. Solving {len(non_zero_cols):,} columns...")

            # Build sparse result by solving only needed columns
            result_rows, result_cols, result_data = [], [], []
            for i, col_idx in enumerate(non_zero_cols):
                if i % 20000 == 0:
                    print(f"  Progress: {i:,}/{len(non_zero_cols):,}")
                k_col = K_csc.getcol(col_idx).toarray().flatten()
                x_col = lu.solve(k_col)  # Fast solve using pre-computed LU
                # Keep only significant values to maintain sparsity
                nonzero_mask = np.abs(x_col) > 1e-6
                nonzero_rows = np.where(nonzero_mask)[0]
                result_rows.extend(nonzero_rows)
                result_cols.extend([col_idx] * len(nonzero_rows))
                result_data.extend(x_col[nonzero_mask])

            # Store as sparse matrix
            self.item_similarity_sparse = csr_matrix(
                (result_data, (result_rows, result_cols)), shape=(n, n), dtype=np.float32
            )
            self.item_similarity = None
            print(f"TALE: Built sparse similarity matrix, nnz={self.item_similarity_sparse.nnz:,}")

        except Exception as e:
            print(f"TALE: LU factorization failed ({e}), falling back to direct solve...")
            # Fallback: try dense solve if memory allows
            try:
                import torch
                A_dense = torch.tensor(A.todense(), dtype=torch.float32)
                K_dense = torch.tensor(K.todense(), dtype=torch.float32)
                B = torch.linalg.solve(A_dense, K_dense)
                self.item_similarity = B.numpy()
                self.item_similarity_sparse = None
                print(f"TALE: Built dense similarity matrix")
            except Exception as e2:
                print(f"TALE: Dense solve also failed ({e2})")
                self.item_similarity_sparse = csr_matrix((n, n), dtype=np.float32)
                self._failed = True

    def _build_user_repr(self, seq):
        """Build position-weighted user representation."""
        batch_size, maxlen = seq.shape
        X = torch.zeros(batch_size, self.num_items + 1)

        for i in range(batch_size):
            valid_mask = seq[i] != 0
            valid_items = seq[i][valid_mask]
            seq_len = valid_items.shape[0]

            if seq_len > 0:
                positions = torch.arange(seq_len, dtype=torch.float32)
                weights = torch.exp(-(seq_len - 1 - positions) / self.tau_inf)
                for j, item in enumerate(valid_items):
                    X[i, item.item()] += weights[j].item()

        return X

    def predict(self, seq, item_indices):
        """Predict scores for candidate items."""
        # If model failed to build, return zeros
        if hasattr(self, '_failed') and self._failed:
            batch_size = seq.shape[0]
            if item_indices.dim() == 1:
                return torch.zeros(batch_size, item_indices.shape[0])
            return torch.zeros_like(item_indices, dtype=torch.float32)

        X = self._build_user_repr(seq)

        # Use sparse or dense similarity matrix
        if self.item_similarity is not None:
            scores = X @ self.item_similarity
        else:
            # Sparse multiplication: dense @ sparse = dense (numpy handles this)
            X_np = X.numpy()
            scores_np = X_np @ self.item_similarity_sparse
            # Result is a numpy matrix, convert to tensor
            if hasattr(scores_np, 'A'):  # numpy matrix
                scores = torch.tensor(scores_np.A, dtype=torch.float32)
            else:
                scores = torch.tensor(np.asarray(scores_np), dtype=torch.float32)

        if item_indices.dim() == 1:
            return scores[:, item_indices]
        return torch.gather(scores, 1, item_indices)

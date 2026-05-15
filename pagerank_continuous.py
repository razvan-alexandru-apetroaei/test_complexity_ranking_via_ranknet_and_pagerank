import numpy as np
import pandas as pd
import time
t0 = time.perf_counter()

# Path to CSV
CSV_PATH = r"path/to/complexity_comparison_test.csv"
START_ID = 1985

# Sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def pagerank_from_pairs_soft(result_df, num_nodes, d=0.85, eps=1e-6, max_iter=100):
    """
    PageRank on pairwise delta data using soft transition probabilities:
      - transition weight from i to j = sigmoid(delta)
      - reverse direction = 1 - sigmoid(delta)
    """
    N = num_nodes
    M = np.zeros((N, N), dtype=float)

    # Fill transition matrix
    for (i, j), delta in zip(result_df['pair'], result_df['delta']):
        u, v = i - 1, j - 1  # 0-indexed
        val = sigmoid(delta)
        M[u, v] = val
        M[v, u] = 1.0 - val

    # Column-normalize
    for col in range(N):
        s = M[:, col].sum()
        if s > 0:
            M[:, col] /= s
        else:
            M[:, col] = 1.0 / N

    # Standard PageRank iteration
    pr = np.full(N, 1 / N)
    teleport = np.full(N, 1 / N)

    for _ in range(max_iter):
        pr_new = (d * M + (1 - d) * teleport) @ pr
        if np.linalg.norm(pr_new - pr, 1) < eps:
            break
        pr = pr_new

    return pr


if __name__ == '__main__':
    # Read CSV
    df = pd.read_csv(CSV_PATH, encoding="utf-8", on_bad_lines="skip")

    # Map texts to integer IDs
    all_texts = pd.concat([df['excerpt1'], df['excerpt2']]).unique()
    text2id   = {txt: idx for idx, txt in enumerate(all_texts, start=1)}
    id2text   = {idx: txt for txt, idx in text2id.items()}

    print('=== Text-ID Mapping Dictionary ===')
    for idx, txt in id2text.items():
        print(f"{idx + START_ID - 1}: {txt}")
    print()

    # Build pairs and delta list
    pairs  = [(text2id[r['excerpt1']], text2id[r['excerpt2']]) for _, r in df.iterrows()]
    deltas = df['delta_target'].astype(float).tolist()
    result_df = pd.DataFrame({'pair': pairs, 'delta': deltas})

    # Compute PageRank with soft transition probabilities
    num_nodes = len(text2id)
    pr_scores = pagerank_from_pairs_soft(result_df, num_nodes)

    # Pairwise accuracy
    true = np.where(result_df['delta'] > 0, 1,
                    np.where(result_df['delta'] < 0, 0, 0.5))
    pred = np.array([
        1 if pr_scores[i-1] > pr_scores[j-1] else 0
        for i, j in result_df['pair']
    ], dtype=float)
    mask = true != 0.5
    accuracy = (pred[mask] == true[mask]).mean()
    print(f"\nPairwise Accuracy (soft labels): {accuracy:.3f}\n")

    # Print PageRank scores
    pr_df = pd.DataFrame({
        'id':       np.arange(START_ID, num_nodes + START_ID),
        'pagerank': pr_scores
    }).sort_values('pagerank', ascending=False)

    pd.set_option("display.max_rows", None)
    print('=== PageRank Results (ID, Score) ===')
    print(pr_df.to_string(index=False, formatters={'pagerank': '{:.6f}'.format}))

    elapsed = int(time.perf_counter() - t0)
    h, rem = divmod(elapsed, 3600)
    m, s   = divmod(rem, 60)
    print(f"\nRuntime: {h:02d}:{m:02d}:{s:02d}")

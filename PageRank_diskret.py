import numpy as np
import pandas as pd
import time                                   # direkt nach den anderen Imports
t0 = time.perf_counter()

# Pfad zur Trainings-CSV
CSV_PATH = r'C:\Users\apetr\Desktop\Bachelorarbeit\archive\complexity_comparison_test.csv'
START_ID = 1985

def pagerank_from_pairs_hard(result_df, num_nodes, d=0.85, eps=1e-6, max_iter=100):
    """
    PageRank-Berechnung auf Basis der Δ-Paare mit harten Übergangswahrscheinlichkeiten:
      • delta>0 ⇒ M[i→j]=1, M[j→i]=0
      • delta<0 ⇒ M[j→i]=1, M[i→j]=0
      • delta=0 ⇒ M[i→j]=M[j→i]=0.5
    """
    N = num_nodes
    M = np.zeros((N, N), dtype=float)

    # Übergangsmatrix füllen
    for (i, j), delta in zip(result_df['pair'], result_df['delta']):
        u, v = i - 1, j - 1  # 0-basiert
        if   delta > 0:
            M[u, v] = 1.0
        elif delta < 0:
            M[v, u] = 1.0
        else:
            M[u, v] = M[v, u] = 0.5

    # Spalten normalisieren
    for col in range(N):
        s = M[:, col].sum()
        if s > 0:
            M[:, col] /= s
        else:
            M[:, col] = 1.0 / N

    # klassischer PageRank
    pr = np.full(N, 1 / N)
    teleport = np.full(N, 1 / N)

    for _ in range(max_iter):
        pr_new = (d * M + (1 - d) * teleport) @ pr
        if np.linalg.norm(pr_new - pr, 1) < eps:
            break
        pr = pr_new

    return pr


if __name__ == '__main__':
    # CSV einlesen
    df = pd.read_csv(CSV_PATH, encoding="utf-8", on_bad_lines="skip")

    # Texte auf IDs zuordnen
    all_texts = pd.concat([df['excerpt1'], df['excerpt2']]).unique()
    text2id   = {txt: idx for idx, txt in enumerate(all_texts, start=1)}
    id2text   = {idx: txt for txt, idx in text2id.items()}

    print('=== Text‑ID Mapping Dictionary ===')
    for idx, txt in id2text.items():
        print(f"{idx + START_ID - 1}: {txt}")
    print()

    # Paare & delta vorbereiten
    pairs  = [(text2id[r['excerpt1']], text2id[r['excerpt2']]) for _, r in df.iterrows()]
    deltas = df['delta_target'].astype(float).tolist()
    result_df = pd.DataFrame({'pair': pairs, 'delta': deltas})

    # PageRank mit diskreten Zielwsk. berechnen
    num_nodes = len(text2id)
    pr_scores = pagerank_from_pairs_hard(result_df, num_nodes)

    # Accuracy
    true = np.where(result_df['delta'] > 0, 1,
                    np.where(result_df['delta'] < 0, 0, 0.5))
    pred = np.array([
        1 if pr_scores[i-1] > pr_scores[j-1] else 0
        for i, j in result_df['pair']
    ], dtype=float)
    mask = true != 0.5
    accuracy = (pred[mask] == true[mask]).mean()
    print(f"\nPairwise‑Accuracy (hard labels): {accuracy:.3f}\n")

    # IDs mit PageRank ausgeben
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
    print(f"\nLaufzeit: {h:02d}:{m:02d}:{s:02d}")

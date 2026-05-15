
import time
t0 = time.perf_counter()

import re, math, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import spacy
from spacy.cli import download as spacy_download

import textstat
from lexicalrichness import LexicalRichness
from collections import Counter

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from wordfreq import zipf_frequency
import matplotlib.pyplot as plt

# Konfiguration
TRAIN_CSV_PATH = r"C:\Users\apetr\Desktop\Bachelorarbeit\archive\complexity_comparison_train.csv"
RANK_CSV_PATH  = r"C:\Users\apetr\Desktop\Bachelorarbeit\archive\complexity_comparison_test.csv"
RANK_ID_COL    = "ID"
RANK_TEXT_COL  = "text"

VAL_TEXT_FRACTION = 0.10   # Anteil Texte für Val
RANDOM_STATE       = 42
PLOT_METRICS       = True

# Training‑Parameter
LR_INIT   = 1e-5
LR_GAMMA  = 0.5     # Faktor, wenn Val‑Loss stagniert
EPOCHS    = 100
EPS       = 1e-4    # Schwelle für Scheduler & EarlyStop
no_gain_lim = 5     # Val‑Patience für Early Stop
hidden_neurons = 64
# ─────────────────────────────────────────────────────────────
print(f"[INFO] Paramater: LR: {LR_INIT}, LR_GAMMA: {LR_GAMMA}, Neuronen: {hidden_neurons}")
# Daten laden
print("[LOAD] Lese Trainings-CSV ...")
df = pd.read_csv(TRAIN_CSV_PATH, encoding="utf-8", on_bad_lines="skip")

required_cols = {"excerpt1", "excerpt2", "delta_target"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Fehlende Spalten in Trainings-CSV: {missing}")

# Texte sammeln + IDs
all_texts = pd.concat([df["excerpt1"], df["excerpt2"]]).unique()
text2id   = {t: i for i, t in enumerate(all_texts, 1)}
id2text   = {i: t for t, i in text2id.items()}

# Paare
pair_list = [(text2id[a], text2id[b]) for a, b in zip(df["excerpt1"], df["excerpt2"])]

# Zielwahrscheinlichkeit
deltas    = df["delta_target"].astype(float).to_numpy()
p_targets = (1.0 / (1.0 + np.exp(-deltas))).astype(np.float32)

# spaCy laden
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("[spaCy] Lade Modell 'en_core_web_sm' ...")
    spacy_download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

_word_re = re.compile(r"[^\W\d_]+", re.UNICODE)


def avg_dep_distance(doc):
    d = [abs(t.i - t.head.i) for t in doc if t.head is not None and t.head != t]
    return float(np.mean(d)) if d else 0.0


def paragraph_stats(txt):
    paras = [p for p in txt.split("\n") if p.strip()]
    lens  = [len(p) for p in paras] or [0]
    return len(paras), float(np.mean(lens))


def list_ratio(txt):
    lines = [l.strip() for l in txt.split("\n") if l.strip()]
    if not lines:
        return 0.0
    list_lines = sum(bool(re.match(r"^(\d+[\).\s]|[-*]\s)", l)) for l in lines)
    return list_lines / len(lines)


def _token_depth(tok):
    d = 0
    cur = tok
    while cur.head is not None and cur.head != cur:
        d += 1
        cur = cur.head
    return d

# Feature‑Funktion

def feats(txt: str) -> dict[str, float]:
    doc = nlp(txt)
    tk  = [t for t in doc if not t.is_space]
    alpha = [t for t in tk if t.is_alpha]
    words_lc = [t.text.lower() for t in alpha]
    counts   = Counter(words_lc)
    hapax    = sum(v == 1 for v in counts.values())
    sentences = list(doc.sents)

    content_pos = {"NOUN", "VERB", "ADJ", "ADV"}
    cohesion    = {"however", "therefore", "moreover", "furthermore", "consequently"}

    syllables_total = textstat.syllable_count(txt)
    para_cnt, p_len = paragraph_stats(txt)
    l_ratio         = list_ratio(txt)
    wlen_var        = float(np.var([len(t.text) for t in alpha])) if alpha else 0.0
    dep_dist        = avg_dep_distance(doc)

    zipfs = [zipf_frequency(t.text.lower(), "en") for t in alpha] if alpha else []
    zipf_mean_full = float(np.mean(zipfs)) if zipfs else 0.0

    w_count = len(alpha)
    tk_count = len(tk)
    sent_count = len(sentences)

    avg_syllables_per_word = syllables_total / w_count if w_count else 0.0
    long_word_ratio        = sum(len(t.text) >= 8 for t in alpha) / w_count if w_count else 0.0
    rare_word_ratio        = sum(z < 3.0 for z in zipfs) / w_count if w_count else 0.0
    high_freq_ratio        = sum(z >= 4.0 for z in zipfs) / w_count if w_count else 0.0
    stopword_ratio         = sum(t.is_stop for t in tk) / tk_count if tk_count else 0.0

    lemmas_stopless = [t.lemma_.lower() for t in tk if t.is_alpha and not t.is_stop]
    unique_lemma_ratio_stopless = (len(set(lemmas_stopless)) / len(lemmas_stopless)) if lemmas_stopless else 0.0

    ner_per_sentence = (len(doc.ents) / sent_count) if sent_count else 0.0
    advrelclause_ratio = (sum(t.dep_ in ("advcl", "relcl") for t in tk) / sent_count) if sent_count else 0.0

    depth_list = []
    for sent in sentences:
        md = 0
        for tok in sent:
            d = _token_depth(tok)
            if d > md:
                md = d
        depth_list.append(md)
    dep_tree_depth_mean = float(np.mean(depth_list)) if depth_list else 0.0
    dep_tree_depth_std  = float(np.std(depth_list))  if depth_list else 0.0

    left_branching_ratio = sum(t.head.i < t.i for t in tk if t.head is not None) / tk_count if tk_count else 0.0
    punctuation_per_token = sum(t.is_punct for t in tk) / tk_count if tk_count else 0.0
    paren_token_ratio = sum(t.text in {"(", ")", "[", "]", "{", "}"} for t in tk) / tk_count if tk_count else 0.0
    quote_token_ratio = sum(t.text in {'"', "'", "“", "”", "‘", "’"} for t in tk) / tk_count if tk_count else 0.0
    comma_per_sentence = (sum(t.text == ',' for t in tk) / sent_count) if sent_count else 0.0

    lr_obj = LexicalRichness(txt)
    base = dict(
        syllable_count       = syllables_total,
        flesch_reading_ease  = textstat.flesch_reading_ease(txt),
        flesch_kincaid_grade = textstat.flesch_kincaid_grade(txt),
        ttr                  = lr_obj.ttr,
        mtld                 = lr_obj.mtld(.72) if lr_obj.words else 0.0,
        hdd                  = lr_obj.hdd(42)   if lr_obj.words else 0.0,
        word_count           = w_count,
        char_count           = len(txt),
        punctuation_count    = sum(t.is_punct for t in tk),
        stopwords_count      = sum(t.is_stop  for t in tk),
        links_count          = sum(t.like_url for t in tk),
        numeric_count        = sum(t.like_num for t in tk),
        avg_word_length      = np.mean([len(t.text) for t in alpha]) if alpha else 0.0,
        lexical_density      = len({t.text for t in tk}) / tk_count if tk_count else 0.0,
        content_word_ratio   = sum(t.pos_ in content_pos for t in tk) / tk_count if tk_count else 0.0,
        hapax_ratio          = hapax / w_count if w_count else 0.0,
        sentence_count       = sent_count,
        avg_sentence_length  = tk_count / sent_count if sent_count else 0.0,
        subclause_ratio      = sum(t.dep_ == "mark" for t in tk) / sent_count if sent_count else 0.0,
        passive_ratio        = sum(t.tag_ == "VBN" and t.dep_ == "auxpass" for t in tk) / tk_count if tk_count else 0.0,
        affix_count          = sum(bool(t.prefix_ or t.suffix_) for t in tk),
        gunning_fog          = textstat.gunning_fog(txt),
        smog_index           = textstat.smog_index(txt),
        coleman_liau         = textstat.coleman_liau_index(txt),
        ner_count            = len(doc.ents),
        ner_density          = len(doc.ents) / tk_count if tk_count else 0.0,
        compound_ratio       = sum(t.dep_ == "compound" for t in tk) / tk_count if tk_count else 0.0,
        cohesion_markers     = sum(t.text.lower() in cohesion for t in tk),
        pronoun_ratio        = sum(t.pos_ == "PRON" for t in tk) / tk_count if tk_count else 0.0,
        avg_dep_dist         = dep_dist,
        avg_zipf_freq        = zipf_mean_full,
        word_len_var         = wlen_var,
        paragraph_count      = para_cnt,
        para_len             = p_len,
        list_ratio           = l_ratio,
    )

    extra = dict(
        avg_syllables_per_word      = avg_syllables_per_word,
        long_word_ratio             = long_word_ratio,
        rare_word_ratio             = rare_word_ratio,
        high_freq_ratio             = high_freq_ratio,
        stopword_ratio              = stopword_ratio,
        unique_lemma_ratio_stopless = unique_lemma_ratio_stopless,
        ner_per_sentence            = ner_per_sentence,
        advrelclause_ratio          = advrelclause_ratio,
        dep_tree_depth_mean         = dep_tree_depth_mean,
        dep_tree_depth_std          = dep_tree_depth_std,
        left_branching_ratio        = left_branching_ratio,
        punctuation_per_token       = punctuation_per_token,
        paren_token_ratio           = paren_token_ratio,
        quote_token_ratio           = quote_token_ratio,
        comma_per_sentence          = comma_per_sentence,
    )

    base.update(extra)
    return base


# Features berechnen
print("[FEATS] Berechne Features für alle Trainings-Texte ...")
feat_df_raw = pd.DataFrame.from_dict(
    {text2id[t]: feats(t) for t in all_texts}, orient="index"
).astype("float32")


# Textweiser Split  (Train / Val)

print("[SPLIT] Textweiser %.0f/%.0f-Split (Train/Val) ..." %
      ((1-VAL_TEXT_FRACTION)*100, VAL_TEXT_FRACTION*100))
all_text_ids = np.array(sorted(feat_df_raw.index))
train_ids, val_ids = train_test_split(
    all_text_ids, test_size=VAL_TEXT_FRACTION,
    random_state=RANDOM_STATE, shuffle=True
)
train_ids = np.sort(train_ids)
val_ids   = np.sort(val_ids)

# Paare nach Split filtern
train_mask = [(a in train_ids) and (b in train_ids) for a, b in pair_list]

val_mask   = [(a in val_ids) or (b in val_ids) for a, b in pair_list]

df_tr = df.loc[train_mask].reset_index(drop=True)
df_va = df.loc[val_mask ].reset_index(drop=True)

print(f"  -> Train-Texte: {len(train_ids):,} | Val-Texte: {len(val_ids):,}")
print(f"  -> Train-Paare: {len(df_tr):,} | Val-Paare: {len(df_va):,}")
print(f"  -> Misch-Paare Val: {df_va.shape[0] - ((df_va['excerpt1'].isin(val_ids)) & (df_va['excerpt2'].isin(val_ids))).sum():,}")

print("[SCALE] Fitte StandardScaler auf Train-Texte und transformiere alle ...")
scaler = StandardScaler()
scaler.fit(feat_df_raw.loc[train_ids])
feat_df = pd.DataFrame(
    scaler.transform(feat_df_raw),
    index=feat_df_raw.index,
    columns=feat_df_raw.columns,
    dtype=np.float32,
)

# Torch-Daten
X = torch.tensor(feat_df.values, dtype=torch.float32)
id_index_map = {tid: i for i, tid in enumerate(feat_df.index.tolist())}

A_tr = torch.tensor(df_tr["excerpt1"].map(text2id).map(id_index_map).to_numpy(), dtype=torch.long)
B_tr = torch.tensor(df_tr["excerpt2"].map(text2id).map(id_index_map).to_numpy(), dtype=torch.long)
P_tr = torch.tensor((1.0 / (1.0 + np.exp(-df_tr["delta_target"].astype(float).to_numpy()))).astype(np.float32))

A_va = torch.tensor(df_va["excerpt1"].map(text2id).map(id_index_map).to_numpy(), dtype=torch.long)
B_va = torch.tensor(df_va["excerpt2"].map(text2id).map(id_index_map).to_numpy(), dtype=torch.long)
P_va = torch.tensor((1.0 / (1.0 + np.exp(-df_va["delta_target"].astype(float).to_numpy()))).astype(np.float32))

# Modell
class ScoreNet(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_neurons),
            nn.ReLU(),
            nn.Linear(hidden_neurons, 1)
        )
    def forward(self, x):
        return self.net(x)

model = ScoreNet(feat_df.shape[1])
optimizer = torch.optim.SGD(model.parameters(), lr=LR_INIT)

# LR‑Scheduler (Val‑Loss gesteuert)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=LR_GAMMA,
    patience=1,
    threshold=EPS,
    min_lr=1e-9
)

# Training
print("[TRAINING] Starte ...")

hist = {"epoch": [], "tr_loss": [], "va_loss": [], "tr_abs": [], "va_abs": [], "tr_acc": [], "va_acc": []}
best_val = float('inf')
pat_ctr  = 0

sigmoid = torch.sigmoid

for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(len(A_tr))
    for idx in perm:
        a = A_tr[idx]; b = B_tr[idx]; p = P_tr[idx]
        o = model(X[a]) - model(X[b])
        loss = F.binary_cross_entropy_with_logits(o, p.unsqueeze(0))
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    with torch.no_grad():
        o_tr   = (model(X[A_tr]) - model(X[B_tr])).squeeze()
        p_tr_p = sigmoid(o_tr)
        tr_loss = F.binary_cross_entropy_with_logits(o_tr, P_tr).item()
        tr_abs  = torch.mean(torch.abs(p_tr_p - P_tr)).item()
        gt_higher_tr   = (P_tr > 0.5)
        pred_higher_tr = (o_tr > 0)
        eval_mask_tr   = (P_tr != 0.5)
        pair_acc_tr    = (pred_higher_tr == gt_higher_tr)[eval_mask_tr].float().mean().item()

        o_va   = (model(X[A_va]) - model(X[B_va])).squeeze()
        p_va_p = sigmoid(o_va)
        va_loss = F.binary_cross_entropy_with_logits(o_va, P_va).item()
        va_abs  = torch.mean(torch.abs(p_va_p - P_va)).item()
        gt_higher_va   = (P_va > 0.5)
        pred_higher_va = (o_va > 0)
        eval_mask_va   = (P_va != 0.5)
        pair_acc_va    = (pred_higher_va == gt_higher_va)[eval_mask_va].float().mean().item()

    #LR‑Scheduler
    prev_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(va_loss)
    new_lr  = optimizer.param_groups[0]["lr"]
    if new_lr < prev_lr:
        print(f"[Scheduler] LR reduziert: {prev_lr:.2e} → {new_lr:.2e}")

    cur_lr = optimizer.param_groups[0]['lr']

    print(
        f"Ep {ep:03d} | Train-Loss {tr_loss:.4f} | Val-Loss {va_loss:.4f} | "
        f"|ΔP|_tr {tr_abs:.4f} | |ΔP|_val {va_abs:.4f} | "
        f"PairAcc_tr {pair_acc_tr:.3f} | PairAcc_val {pair_acc_va:.3f} | LR {cur_lr:.4g}"
    )

    #History
    hist["epoch"].append(ep)
    hist["tr_loss"].append(tr_loss); hist["va_loss"].append(va_loss)
    hist["tr_abs"].append(tr_abs);   hist["va_abs"].append(va_abs)
    hist["tr_acc"].append(pair_acc_tr); hist["va_acc"].append(pair_acc_va)

    #Early‑Stopping
    if va_loss + EPS < best_val:
        best_val = va_loss
        pat_ctr  = 0
        torch.save(model.state_dict(), "ranknet_best.pt")
    else:
        pat_ctr += 1
        if pat_ctr >= no_gain_lim:
            print("⏹ Early Stop – keine Val-Verbesserung.")
            break

# Plots
if PLOT_METRICS:
    epc = hist["epoch"]
    plt.figure(figsize=(8, 4))
    plt.plot(epc, hist["tr_loss"], label="Train-Loss")
    plt.plot(epc, hist["va_loss"], label="Val-Loss")
    plt.ylabel("BCE"); plt.xlabel("Epoche"); plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(epc, hist["tr_abs"], label="|σ(o)-p| Train")
    plt.plot(epc, hist["va_abs"], label="|σ(o)-p| Val")
    plt.ylabel("Absolute Differenz"); plt.xlabel("Epoche")
    plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(epc, hist["tr_acc"], label="Accuracy Train")
    plt.plot(epc, hist["va_acc"], label="Accuracy Val")
    plt.ylabel("Richtungs-Accuracy"); plt.xlabel("Epoche")
    plt.ylim(0, 1); plt.legend(); plt.tight_layout(); plt.show()


# Bestes Modell laden
print("[MODEL] Lade bestes Val-Modell für Scoring ...")
model.load_state_dict(torch.load("ranknet_best.pt", map_location="cpu"))
model.eval()

# Scores (Train/Val)

print("[SCORE] Berechne Scores für alle Trainings-Texte (global) ...")
with torch.no_grad():
    logits = model(X).squeeze()
raw_scores = logits.cpu().numpy()

score_df = (pd.DataFrame({
    "ID": feat_df.index.values,
    "Score": raw_scores,
    "Split": np.where(np.isin(feat_df.index, train_ids), "Train",
                      np.where(np.isin(feat_df.index, val_ids), "Val", "—"))
})
            .sort_values("Score", ascending=False)
            .reset_index(drop=True))

pd.set_option("display.max_rows", None, "display.float_format", "{:.6f}".format)
print("\n===== Global Scores (Train + Val) =====")
print(score_df.to_string(index=False))

#Test‑CSV einlesen & Ranking
TEST_CSV_PATH = RANK_CSV_PATH
read_cfg      = dict(encoding="utf-8", on_bad_lines="skip")

print("\n[TEST] Lese", TEST_CSV_PATH)
df_test = pd.read_csv(TEST_CSV_PATH, **read_cfg)

required_cols = {"excerpt1", "excerpt2", "delta_target"}
missing = required_cols - set(df_test.columns)
if missing:
    raise ValueError(f"Test‑CSV fehlen Spalten: {missing}")

# neue Texte ergänzen & Features berechnen
new_texts = pd.concat([df_test["excerpt1"], df_test["excerpt2"]]).unique()
new_texts = [t for t in new_texts if t not in text2id]

if new_texts:
    print(f"[TEST] {len(new_texts)} neue Texte – Feature‑Berechnung …")
    next_id = max(text2id.values())
    new_feat_dict = {}
    for t in new_texts:
        next_id += 1
        text2id[t] = next_id
        id2text[next_id] = t
        new_feat_dict[next_id] = feats(t)

    new_feat_df = (
        pd.DataFrame.from_dict(new_feat_dict, orient="index")
        .reindex(columns=feat_df_raw.columns, fill_value=0.0)
        .astype("float32")
    )
    feat_df_raw = pd.concat([feat_df_raw, new_feat_df])

#Feature‑Transformation (fit‑Scaler aus dem Training)
feat_arr_full = scaler.transform(feat_df_raw.loc[sorted(feat_df_raw.index)])
feat_df_full  = pd.DataFrame(
    feat_arr_full,
    index=sorted(feat_df_raw.index),
    columns=feat_df_raw.columns,
    dtype="float32",
)

X_full = torch.tensor(feat_df_full.values, dtype=torch.float32)
idx_full = {gid: i for i, gid in enumerate(feat_df_full.index.tolist())}

# Index‑Tensoren für Paare
def _to_index(series):
    return torch.tensor([idx_full[text2id.get(t)] for t in series], dtype=torch.long)

A_te = _to_index(df_test["excerpt1"])
B_te = _to_index(df_test["excerpt2"])
P_te = torch.tensor(
    (1.0 / (1.0 + np.exp(-df_test["delta_target"].astype(float).to_numpy()))).astype(np.float32)
)

# Modell laden
model.load_state_dict(torch.load("ranknet_best.pt", map_location="cpu"))
model.eval()

with torch.no_grad():
    logits_te = (model(X_full[A_te]) - model(X_full[B_te])).squeeze()

mask = P_te != 0.5
coverage = mask.float().mean().item()
pair_acc_test = (
    ((logits_te > 0) == (P_te > 0.5))[mask].float().mean().item()
    if mask.any() else float("nan")
)

print(f"[TEST] Coverage (P≠0.5): {coverage*100:.2f}% | PairAccuracy: {pair_acc_test:.3f}")

# ───────────────────────────────────────────────────────────────
# 4) Ranking
unique_test_texts = pd.unique(pd.concat([df_test["excerpt1"], df_test["excerpt2"]]))
test_indices = torch.tensor([idx_full[text2id[t]] for t in unique_test_texts], dtype=torch.long)

with torch.no_grad():
    test_scores = model(X_full[test_indices]).squeeze().cpu().numpy()

rank_df = (pd.DataFrame({
    "ID":   [text2id[t] for t in unique_test_texts],
    "Text": unique_test_texts,
    "Score": test_scores
})
           .sort_values("Score", ascending=False)
           .reset_index(drop=True))

pd.set_option("display.max_rows", None, "display.float_format", "{:.6f}".format)
print("\n===== Ranking der Test‑Texte (höher = ‚leichter‘) =====")
print(rank_df.to_string(index=False))

print("\n[FERTIG]")

elapsed = int(time.perf_counter() - t0)
h, rem = divmod(elapsed, 3600)
m, s   = divmod(rem, 60)
print(f"\nLaufzeit: {h:02d}:{m:02d}:{s:02d}")
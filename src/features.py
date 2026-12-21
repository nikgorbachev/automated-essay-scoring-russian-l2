"""Canonical Russian L2 linguistic feature extraction (19 core + 5 Helsinki CEFR lexical ratios).

Aligned 1-to-1 with `data/processed/training_data_clean.csv` via `essay_idx`.
- Keeps raw length metrics (`raw_word_count`, `raw_char_count`, `log_word_count`) strictly
  separate from the length-agnostic 19/24 feature sets so length-confounding ablations
  are clean and explicit.
- Logs the SMOG zero-variance floor effect (~3.12 on Cyrillic learner texts) automatically.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CORE_19_FEATURES: List[str] = [
    "sent_len_tokens_mean",
    "sent_len_tokens_max",
    "token_len_chars_mean",
    "token_len_chars_max",
    "mattr",
    "lexical_density",
    "noun_ratio",
    "verb_ratio",
    "adj_ratio",
    "pron_ratio",
    "function_word_ratio",
    "clauses_per_sentence",
    "avg_tree_depth",
    "ari",
    "fres",
    "smog",
    "cli",
    "sp_rate",
    "gr_rate",
]

LEXICAL_5_FEATURES: List[str] = [
    "ratio_a1",
    "ratio_a2",
    "ratio_b1",
    "ratio_b2",
    "ratio_c1",
]

EXTENDED_24_FEATURES: List[str] = CORE_19_FEATURES + LEXICAL_5_FEATURES
EXTENDED_23_NO_SMOG: List[str] = [c for c in EXTENDED_24_FEATURES if c != "smog"]
LENGTH_ONLY_FEATURES: List[str] = ["raw_word_count", "raw_char_count", "log_word_count"]
EXTENDED_24_PLUS_LENGTH: List[str] = EXTENDED_24_FEATURES + ["raw_word_count", "log_word_count"]


def compute_mattr(words: Sequence[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (Covington & McFall, 2010)."""
    lowered = [w.lower() for w in words if w]
    n = len(lowered)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(lowered)) / n
    scores = [len(set(lowered[i : i + window])) / window for i in range(n - window + 1)]
    return sum(scores) / len(scores)


def load_disjoint_cefr_vocab(vocab_dir: Path) -> Dict[str, set]:
    """Load Helsinki CEFR Russian vocabulary lists (A1-C1) in strictly disjoint mode.

    Each lemma is assigned strictly to the lowest CEFR level in which it appears.
    """
    levels = ("a1", "a2", "b1", "b2", "c1")
    vocab_sets: Dict[str, set] = {}
    seen: set = set()
    for lvl in levels:
        fpath = vocab_dir / f"new_vocab_{lvl}.txt"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing Helsinki CEFR vocabulary file: {fpath}")
        raw_words = {
            line.strip().lower()
            for line in fpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        vocab_sets[lvl] = raw_words - seen
        seen.update(raw_words)
    return vocab_sets


def compute_cefr_vocab_ratios(lemmas: Sequence[str], vocab_sets: Dict[str, set]) -> Dict[str, float]:
    """Token-level disjoint CEFR lemma coverage ratios (ratio_a1 .. ratio_c1)."""
    n = len(lemmas)
    if n == 0:
        return {f"ratio_{lvl}": 0.0 for lvl in ("a1", "a2", "b1", "b2", "c1")}
    out: Dict[str, float] = {}
    for lvl in ("a1", "a2", "b1", "b2", "c1"):
        vset = vocab_sets[lvl]
        out[f"ratio_{lvl}"] = sum(1 for lem in lemmas if lem in vset) / n
    return out


def compute_length_features(text: str) -> Dict[str, float]:
    """Volume metrics stored separately strictly for length-confounding ablations."""
    wc = len(text.split())
    cc = len(text)
    return {
        "raw_word_count": float(wc),
        "raw_char_count": float(cc),
        "log_word_count": math.log1p(wc),
    }


def extract_core_19_for_corpus(
    texts: Sequence[str],
    spacy_model: str = "ru_core_news_md",
    use_languagetool: bool = True,
) -> Tuple[List[Dict[str, float]], List[List[str]]]:
    """Extract the 19 core linguistic features + spaCy lemmas for every cleaned essay.

    Intended for execution in Colab or an NLP environment with spacy, stanza, textstat,
    and language_tool_python installed.
    """
    import importlib
    import numpy as np
    import spacy
    import stanza
    import textstat

    try:
        nlp_spacy = spacy.load(spacy_model)
    except OSError:
        from spacy.cli import download as spacy_download

        spacy_download(spacy_model)
        importlib.invalidate_caches()
        nlp_spacy = spacy.load(spacy_model)
    nlp_stanza = stanza.Pipeline("ru", processors="tokenize,pos,lemma,depparse", verbose=False)

    lt_tool = None
    if use_languagetool:
        import language_tool_python

        lt_tool = language_tool_python.LanguageTool("ru-RU")

    rows: List[Dict[str, float]] = []
    all_lemmas: List[List[str]] = []

    for text in texts:
        doc_spacy = nlp_spacy(text)
        doc_stanza = nlp_stanza(text)

        sentences = list(doc_spacy.sents)
        tokens = list(doc_spacy)
        alpha_tokens = [t for t in tokens if t.is_alpha]
        words = [t.text for t in alpha_tokens]
        lemmas = [t.lemma_.lower() for t in alpha_tokens]
        all_lemmas.append(lemmas)

        num_tokens = max(len(tokens), 1)
        num_words = max(len(words), 1)

        sent_lens = [len([t for t in s if t.is_alpha]) for s in sentences] or [0]
        tok_lens = [len(w) for w in words] or [0]

        content_words = [t for t in doc_spacy if t.pos_ in ("NOUN", "VERB", "ADJ", "ADV")]
        func_words = [t for t in doc_spacy if t.pos_ in ("ADP", "AUX", "SCONJ", "CCONJ", "PART", "PRON", "DET")]
        pos_counts = doc_spacy.count_by(spacy.attrs.POS)

        # Dependency tree depth & finite-verb clause count via Stanza
        depths: List[int] = []
        total_clauses = 0
        for sent in doc_stanza.sentences:
            nodes = {w.id: w for w in sent.words}

            def _depth(nid: int, seen: set) -> int:
                if nid == 0 or nid in seen or nid not in nodes:
                    return 0
                seen.add(nid)
                head_id = nodes[nid].head
                if head_id == 0:
                    return 1
                return 1 + _depth(head_id, seen)

            s_depths = [_depth(w.id, set()) for w in sent.words]
            if s_depths:
                depths.append(max(s_depths))

            for w in sent.words:
                if w.upos == "VERB" and w.feats and "VerbForm=Fin" in w.feats:
                    total_clauses += 1
                elif w.deprel in ("ccomp", "advcl", "acl", "acl:relcl"):
                    total_clauses += 1

        n_stanza_sents = max(len(doc_stanza.sentences), 1)
        avg_tree_depth = float(np.mean(depths)) if depths else 0.0
        clauses_per_sent = total_clauses / n_stanza_sents

        # LanguageTool spelling & grammatical error rates per 100 tokens
        sp_rate = 0.0
        gr_rate = 0.0
        if lt_tool is not None and text.strip():
            matches = lt_tool.check(text)
            sp_cnt = 0
            gr_cnt = 0
            for m in matches:
                cat = (getattr(m, "category", "") or "").upper()
                rule_id = (getattr(m, "ruleId", "") or "").upper()
                if "CASING" in cat or "UPPERCASE" in rule_id:
                    continue
                if "TYPOS" in cat or "SPELL" in rule_id or "MORFOLOGIK" in rule_id:
                    sp_cnt += 1
                else:
                    gr_cnt += 1
            sp_rate = 100.0 * sp_cnt / num_tokens
            gr_rate = 100.0 * gr_cnt / num_tokens

        feat_row: Dict[str, float] = {
            "sent_len_tokens_mean": float(np.mean(sent_lens)),
            "sent_len_tokens_max": float(np.max(sent_lens)),
            "token_len_chars_mean": float(np.mean(tok_lens)),
            "token_len_chars_max": float(np.max(tok_lens)),
            "mattr": compute_mattr(words, window=50),
            "lexical_density": len(content_words) / num_words,
            "noun_ratio": pos_counts.get(spacy.symbols.NOUN, 0) / num_tokens,
            "verb_ratio": pos_counts.get(spacy.symbols.VERB, 0) / num_tokens,
            "adj_ratio": pos_counts.get(spacy.symbols.ADJ, 0) / num_tokens,
            "pron_ratio": pos_counts.get(spacy.symbols.PRON, 0) / num_tokens,
            "function_word_ratio": len(func_words) / num_tokens,
            "clauses_per_sentence": float(clauses_per_sent),
            "avg_tree_depth": avg_tree_depth,
            "ari": float(textstat.automated_readability_index(text)),
            "fres": float(textstat.flesch_reading_ease(text)),
            "smog": float(textstat.smog_index(text)),
            "cli": float(textstat.coleman_liau_index(text)),
            "sp_rate": sp_rate,
            "gr_rate": gr_rate,
        }
        feat_row.update(compute_length_features(text))
        rows.append(feat_row)

    if lt_tool is not None:
        lt_tool.close()

    return rows, all_lemmas


def diagnose_feature_matrix(
    feature_rows: Sequence[Dict[str, Any]],
    feature_cols: Sequence[str],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute PII-free variance, missingness, and length-correlation diagnostics."""
    n = len(feature_rows)
    wc = [float(r.get("raw_word_count", 0.0)) for r in feature_rows]
    wc_mean = sum(wc) / max(n, 1)
    wc_var = sum((x - wc_mean) ** 2 for x in wc) / max(n, 1)
    wc_std = math.sqrt(wc_var)

    stats: Dict[str, Any] = {}
    near_constant: List[str] = []
    for col in feature_cols:
        vals = [float(r[col]) for r in feature_rows if r.get(col) not in (None, "", "nan")]
        nan_cnt = n - len(vals)
        mean = sum(vals) / max(len(vals), 1)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
        std = math.sqrt(var)
        if std < 1e-6:
            near_constant.append(col)
            r_len = 0.0
        elif wc_std < 1e-6 or len(vals) != n:
            r_len = 0.0
        else:
            cov = sum((v - mean) * (w - wc_mean) for v, w in zip(vals, wc)) / n
            r_len = cov / (std * wc_std)
        stats[col] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "min": round(min(vals), 4) if vals else 0.0,
            "max": round(max(vals), 4) if vals else 0.0,
            "nan_count": nan_cnt,
            "pearson_r_with_word_count": round(r_len, 4),
        }

    report = {
        "n_rows": n,
        "n_features": len(feature_cols),
        "near_constant_features": near_constant,
        "features": stats,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

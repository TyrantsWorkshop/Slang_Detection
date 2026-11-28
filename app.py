"""SLANG.AI — 3-Page Editorial & Anime.js 3D Spatial Web Demo for Slang & Hate Speech Toxicity Detection."""
from __future__ import annotations

import base64
import csv
import io
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

from train import normalize_chat

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

CODE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = CODE_DIR / "artifacts"
LEXICON_PATH = CODE_DIR / "lexicon_refined_1209.csv"
IMAGE_ALPHA_PATH = CODE_DIR / "ascend_alpha.png"
IMAGE_RAW_PATH = CODE_DIR / "ascend.png"
ANIME_JS_PATH = CODE_DIR / "anime.min.js"
MODEL_JS_PATH = CODE_DIR / "model_weights.js"

print("Loading trained models...")
lr_model = joblib.load(ARTIFACT_DIR / "logistic_regression_pipeline.joblib")
svm_model = joblib.load(ARTIFACT_DIR / "linear_svm_calibrated_pipeline.joblib")
tfidf = lr_model.named_steps["tfidf"]
lr_clf = lr_model.named_steps["clf"]
svm_clf = svm_model.named_steps.get("clf") or svm_model.named_steps.get("classifier")
feature_names = tfidf.get_feature_names_out()
coefs = lr_clf.coef_.ravel()

slang_lex, toxic_lex, game_lex = set(), set(), set()
if LEXICON_PATH.exists():
    df_lex = pd.read_csv(LEXICON_PATH)
    slang_lex = set(df_lex["S"].dropna().astype(str).str.lower().str.strip()) if "S" in df_lex else set()
    toxic_lex = set(df_lex["T"].dropna().astype(str).str.lower().str.strip()) if "T" in df_lex else set()
    game_lex = (
        (set(df_lex["D"].dropna().astype(str).str.lower().str.strip()) if "D" in df_lex else set())
        | (set(df_lex["C"].dropna().astype(str).str.lower().str.strip()) if "C" in df_lex else set())
    )


@lru_cache(maxsize=2048)
def score_single_dict(text: str) -> dict:
    norm = normalize_chat(text)
    if not norm:
        return {
            "text": text,
            "normalized": "",
            "lr_toxic_prob": 0.0,
            "lr_non_toxic_prob": 1.0,
            "svm_toxic_prob": 0.0,
            "prediction": "Non-Toxic",
            "is_toxic": False,
            "tokens": [],
            "feature_contributions": [],
        }

    vec = tfidf.transform([norm])
    lr_tox = float(lr_clf.predict_proba(vec)[0, 1])
    svm_tox = float(svm_clf.predict_proba(vec)[0, 1])

    raw_tokens = re.findall(r"[a-z0-9']+", norm)
    tagged_tokens = []
    for tok in raw_tokens:
        tags = []
        if tok in slang_lex:
            tags.append("Slang · S")
        if tok in toxic_lex:
            tags.append("Toxic Lexicon · T")
        if tok in game_lex:
            tags.append("Game Term · D/C")
        tagged_tokens.append({"token": tok, "tags": tags})

    nonzero_cols = vec.nonzero()[1]
    intercept = float(lr_clf.intercept_[0])  # -1.1133 baseline bias toward Non-Toxic
    n_active = max(len(nonzero_cols), 1)
    intercept_share = intercept / n_active
    contribs = []
    for col_idx in nonzero_cols:
        tfidf_val = float(vec[0, col_idx])
        raw_weight = float(coefs[col_idx])
        # Net log-odds contribution including the model's negative baseline intercept (-1.1133)
        # so neutral words like "friend" (+0.45 + -1.11 = -0.66) correctly show as Non-Toxic (-)
        net_impact = (tfidf_val * raw_weight) + intercept_share
        net_weight = raw_weight + intercept
        contribs.append({
            "ngram": str(feature_names[col_idx]),
            "tfidf": round(tfidf_val, 3),
            "weight": round(net_weight, 3),
            "impact": round(net_impact, 4),
        })
    contribs.sort(key=lambda d: abs(d["impact"]), reverse=True)

    return {
        "text": text,
        "normalized": norm,
        "lr_toxic_prob": round(lr_tox, 4),
        "lr_non_toxic_prob": round(1.0 - lr_tox, 4),
        "svm_toxic_prob": round(svm_tox, 4),
        "prediction": "Toxic / Hate Speech" if lr_tox >= 0.5 else "Non-Toxic",
        "is_toxic": lr_tox >= 0.5,
        "tokens": tagged_tokens,
        "feature_contributions": contribs[:8],
    }


def score_batch(lines: list[str], source_name: str = "Direct Input") -> dict:
    clean_lines = [ln.strip() for ln in lines if ln and ln.strip()]
    unified_text = re.sub(r"\s+", " ", " ".join(clean_lines)).strip()
    if not unified_text:
        unified_text = "gg ez noob stop feeding mid"
    item = score_single_dict(unified_text)
    sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", unified_text) if s.strip()]
    words = re.findall(r"\S+", unified_text)
    return {
        "source_name": source_name,
        "total_found": 1,
        "analyzed_count": 1,
        "sentence_count": max(len(sentences), 1),
        "word_count": len(words),
        "toxic_count": 1 if item["is_toxic"] else 0,
        "safe_count": 0 if item["is_toxic"] else 1,
        "mean_toxic_prob": item["lr_toxic_prob"],
        "items": [item],
    }


def extract_lines_from_file(filename: str, raw_bytes: bytes) -> list[str]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        if PdfReader is not None:
            reader = PdfReader(io.BytesIO(raw_bytes))
            extracted = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                for line in txt.splitlines():
                    s = line.strip()
                    if len(s) >= 2:
                        extracted.append(s)
            if extracted:
                return extracted
        text_fallback = raw_bytes.decode("latin-1", errors="ignore")
        candidates = re.findall(r"\(([^\(\)]{3,200})\)", text_fallback)
        return [c.strip() for c in candidates if re.search(r"[A-Za-z]{3}", c)]

    text_content = raw_bytes.decode("utf-8", errors="replace")
    if lower.endswith(".csv"):
        reader = csv.reader(io.StringIO(text_content))
        rows = list(reader)
        if not rows:
            return []
        header = [h.strip().lower() for h in rows[0]]
        text_col_idx = 0
        for candidate in ("utterance", "content", "text", "message", "chat", "sentence", "body"):
            if candidate in header:
                text_col_idx = header.index(candidate)
                rows = rows[1:]
                break
        else:
            if any(h in ("id", "label", "class", "intent", "intentclass") for h in header):
                rows = rows[1:]
        extracted = []
        for r in rows:
            if len(r) > text_col_idx and r[text_col_idx].strip():
                extracted.append(r[text_col_idx].strip())
        return extracted

    return [ln.strip() for ln in text_content.splitlines() if ln.strip()]


PRESETS = [
    "gg ez noob stop feeding mid you idiot",
    "you are a complete idiot and nobody likes you",
    "i respectfully disagree with your point today",
    "that new movie soundtrack was sick and insane",
    "gg ez noob stop feeding mid",
    "thank you so much for helping me solve this issue",
    "afk push mid fast team wp",
]
PRECOMPUTED_PRESETS = {p: score_single_dict(p) for p in PRESETS}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SLANG.AI — Slang & Toxicity NLP Intelligence</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<script src="/anime.min.js" onerror="this.onerror=null;this.src='https://cdnjs.cloudflare.com/ajax/libs/animejs/3.2.2/anime.min.js';"></script>
<script src="/model_weights.js"></script>
<style>
  :root {
    --paper-top: #f4f3ef;
    --paper-bot: #eceae3;
    --ink: #191b1e;
    --ink-82: rgba(25, 27, 30, 0.82);
    --muted: rgba(25, 27, 30, 0.62);
    --dim: rgba(25, 27, 30, 0.42);
    --hairline: rgba(25, 27, 30, 0.14);
    --slate: #5c6b78;
    --toxic: #b43c3c;
    --safe: #2d6a4f;
  }

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  html, body {
    inline-size: 100%;
    min-block-size: 100vh;
    min-block-size: 100dvh;
    background: var(--paper-top);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }

  /* Z-INDEX 0: Full-Viewport Off-White Paper Backdrop */
  .backdrop {
    position: fixed;
    inset: 0;
    inline-size: 100%;
    block-size: 100vh;
    block-size: 100dvh;
    z-index: 0;
    pointer-events: none;
    background:
      radial-gradient(125% 95% at 50% 42%, rgba(92, 107, 120, 0.09), transparent 64%),
      linear-gradient(180deg, transparent 78%, rgba(25, 27, 30, 0.045) 100%),
      linear-gradient(180deg, var(--paper-top) 0%, var(--paper-bot) 100%);
  }

  /* Z-INDEX 1: Full-Viewport Paper Texture Grain */
  .grain {
    position: fixed;
    inset: 0;
    inline-size: 100%;
    block-size: 100vh;
    block-size: 100dvh;
    z-index: 1;
    opacity: 0.35;
    pointer-events: none;
    background-image: radial-gradient(rgba(25, 27, 30, 0.05) 1px, transparent 1px);
    background-size: 4px 4px;
  }

  /* Z-INDEX 2: Edge-to-Edge Full-Viewport Alpha Halftone Hands (Hero Only) */
  .art-wrap {
    position: fixed;
    inset: 0;
    inline-size: 100%;
    block-size: 100vh;
    block-size: 100dvh;
    z-index: 2;
    pointer-events: none;
    overflow: clip;
    backface-visibility: hidden;
    transition: opacity 0.45s ease;
  }

  body.on-subpage .art-wrap,
  body.on-subpage .art-glow {
    opacity: 0 !important;
    pointer-events: none;
  }

  .art-img {
    display: block;
    inline-size: 100%;
    block-size: 100%;
    aspect-ratio: 1376 / 768;
    object-fit: cover;
    object-position: center 48%;
    opacity: 0;
    transform-origin: 50% 48%;
    will-change: transform, opacity;
    backface-visibility: hidden;
    animation:
      softIn 1.4s cubic-bezier(0.16, 1, 0.3, 1) forwards,
      kenburns 22s ease-in-out infinite alternate;
  }

  @media (max-aspect-ratio: 4/5) {
    .art-img {
      object-fit: contain;
      object-position: center 44%;
    }
  }

  body.on-subpage .art-img {
    animation-play-state: paused;
  }

  /* Z-INDEX 3: Viewport-Proportional Center Legibility Bloom */
  .art-glow {
    position: fixed;
    inset: 0;
    inline-size: 100%;
    block-size: 100vh;
    block-size: 100dvh;
    z-index: 3;
    pointer-events: none;
    background: radial-gradient(
      ellipse 46% 42% at 50% 47%,
      rgba(244, 243, 239, 0.94) 0%,
      rgba(244, 243, 239, 0.66) 40%,
      transparent 74%
    );
    transition: opacity 0.45s ease;
  }

  /* VIEW PAGES */
  .view-page {
    position: relative;
    z-index: 10;
    inline-size: 100%;
    min-block-size: 100vh;
    min-block-size: 100dvh;
    display: none;
    flex-direction: column;
  }

  #view-hero.view-page {
    block-size: 100vh;
    block-size: 100dvh;
    overflow: clip;
  }

  .view-page.active {
    display: flex;
  }

  /* Top Editorial Nav */
  nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 28px 56px;
    flex-shrink: 0;
  }

  .brand {
    display: inline-flex;
    align-items: center;
    gap: 11px;
    text-decoration: none;
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 20px;
    letter-spacing: 0.05em;
    cursor: pointer;
  }

  .brand svg {
    width: 17px;
    height: 17px;
    color: var(--slate);
    flex-shrink: 0;
  }

  .nav-links {
    display: flex;
    align-items: center;
    gap: 36px;
    list-style: none;
  }

  .nav-links a {
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    font-size: 14.5px;
    color: var(--muted);
    text-decoration: none;
    transition: color 0.2s ease;
    cursor: pointer;
  }

  .nav-links a:hover,
  .nav-links a.active-link {
    color: var(--ink);
  }

  /* =========================================================================
     PAGE 1: UNTOUCHED 100VH HERO SECTION
     ========================================================================= */
  .hero {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 0 24px 68px;
  }

  .kicker {
    display: inline-flex;
    align-items: center;
    gap: 14px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.4em;
    text-transform: uppercase;
    color: var(--slate);
    margin-bottom: 26px;
  }

  .kicker::before,
  .kicker::after {
    content: "";
    display: block;
    width: 28px;
    height: 1px;
    background: rgba(92, 107, 120, 0.48);
  }

  h1 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(46px, 6.2vw, 84px);
    line-height: 1.0;
    letter-spacing: -0.04em;
    color: var(--ink);
    margin-bottom: 26px;
  }

  h1 .line-light {
    display: block;
    font-weight: 400;
    color: var(--ink-82);
  }

  h1 .line-bold {
    display: block;
    font-weight: 800;
    color: var(--ink);
    margin-top: 4px;
  }

  .sub {
    font-family: 'Inter', sans-serif;
    font-weight: 400;
    font-size: clamp(16px, 1.35vw, 18.5px);
    color: var(--muted);
    max-width: 490px;
    line-height: 1.55;
    margin-bottom: 36px;
  }

  .primary-cta {
    display: inline-flex;
    align-items: center;
    gap: 11px;
    font-family: 'Manrope', sans-serif;
    font-weight: 600;
    font-size: 15.5px;
    color: var(--paper-top);
    background: var(--ink);
    border: none;
    padding: 15px 30px;
    border-radius: 999px;
    cursor: pointer;
    box-shadow: 0 14px 34px -12px rgba(25, 27, 30, 0.45);
    transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.22s ease;
  }

  .primary-cta:hover {
    transform: translate3d(0, -2px, 0);
    box-shadow: 0 18px 40px -10px rgba(25, 27, 30, 0.58);
  }

  .primary-cta svg {
    width: 15px;
    height: 15px;
    transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  }

  .primary-cta:hover svg {
    transform: translate3d(3px, 0, 0);
  }

  .corner-left,
  .corner-right {
    position: fixed;
    bottom: 30px;
    z-index: 11;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11.5px;
    font-weight: 400;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--dim);
  }
  .corner-left { left: 56px; }
  .corner-right {
    right: 56px;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    cursor: pointer;
    transition: color 0.2s ease;
  }
  .corner-right:hover { color: var(--ink); }
  .corner-right svg { width: 13px; height: 13px; opacity: 0.7; }

  /* =========================================================================
     PAGE 2: PART 1 — 3D EDITORIAL INPUT & DOCUMENT INGESTION STUDIO
     ========================================================================= */
  .compose-stage {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 12px 36px 44px;
    perspective: 1400px;
  }

  .compose-monolith {
    width: min(880px, 100%);
    transform-style: preserve-3d;
  }

  .compose-header {
    text-align: center;
    margin-bottom: 24px;
  }

  .compose-header h2 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(28px, 3.6vw, 44px);
    font-weight: 800;
    letter-spacing: -0.035em;
    color: var(--ink);
    outline: none;
  }

  .compose-header h2 span {
    font-weight: 400;
    color: var(--muted);
  }

  /* Open Editorial Writing Canvas — No Box Grid */
  .editorial-well {
    position: relative;
    background: linear-gradient(180deg, rgba(255,255,255,0.68) 0%, rgba(244,243,239,0.45) 100%);
    border-top: 2px solid var(--ink);
    border-bottom: 1px solid var(--hairline);
    padding: 22px 26px 18px;
    box-shadow: 0 28px 60px -28px rgba(25, 27, 30, 0.14);
  }

  .well-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 10px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--slate);
  }

  textarea.editorial-textarea {
    width: 100%;
    height: 124px;
    background: transparent;
    border: none;
    outline: none;
    resize: vertical;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(16px, 1.6vw, 20px);
    font-weight: 500;
    line-height: 1.5;
    color: var(--ink);
    letter-spacing: -0.015em;
  }

  textarea.editorial-textarea::placeholder {
    color: rgba(25, 27, 30, 0.32);
  }

  /* Floating 3D File Ingestion Ribbon (.CSV, .TXT, .PDF) */
  .ingestion-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px dashed rgba(25, 27, 30, 0.16);
    flex-wrap: wrap;
  }

  .drop-portal {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 16px;
    border-radius: 999px;
    border: 1px solid rgba(25, 27, 30, 0.22);
    background: rgba(244, 243, 239, 0.9);
    cursor: pointer;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }

  .drop-portal:hover,
  .drop-portal.dragover {
    border-color: var(--ink);
    box-shadow: 0 12px 26px -12px rgba(25, 27, 30, 0.25);
  }

  .drop-portal svg {
    width: 16px;
    height: 16px;
    color: var(--slate);
    flex-shrink: 0;
  }

  .drop-portal-text {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
  }

  .drop-portal-formats {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    color: var(--slate);
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(92, 107, 120, 0.12);
  }

  .compose-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 20px;
    gap: 14px;
    flex-wrap: wrap;
  }

  .preset-stream {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    flex-wrap: balance;
  }

  .stream-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.05em;
    color: var(--muted);
    background: rgba(255, 255, 255, 0.45);
    border: 1px solid rgba(25, 27, 30, 0.16);
    padding: 7px 13px;
    border-radius: 999px;
    cursor: pointer;
    transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  }

  .stream-pill:hover {
    color: var(--ink);
    border-color: var(--ink);
    background: rgba(255, 255, 255, 0.85);
  }

  /* =========================================================================
     PAGE 3: PARTS 2, 3 & 4 — SEPARATE 3D SPATIAL RESULTS EXPERIENCE
     ========================================================================= */
  .results-stage {
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 24px;
    padding: 0 48px 32px;
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
    perspective: 1400px;
  }

  /* Top Batch / Multi-Line 3D Filmstrip Selector */
  .batch-ribbon {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 8px 0 12px;
    border-bottom: 1px solid var(--hairline);
    flex-wrap: wrap;
  }

  .batch-meta {
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--slate);
  }

  .batch-meta strong {
    color: var(--ink);
    font-weight: 500;
  }

  .line-carousel {
    display: flex;
    align-items: center;
    gap: 8px;
    overflow-x: auto;
    max-width: 100%;
    padding: 4px 2px;
    scrollbar-width: thin;
  }

  .line-node {
    flex-shrink: 0;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--hairline);
    background: rgba(255, 255, 255, 0.5);
    color: var(--muted);
    cursor: pointer;
  }

  .line-node.active {
    background: var(--ink);
    color: var(--paper-top);
    border-color: var(--ink);
    box-shadow: 0 8px 20px -8px rgba(25, 27, 30, 0.45);
  }

  .dot-indicator {
    width: 6px;
    height: 6px;
    border-radius: 50%;
  }
  .dot-toxic { background: var(--toxic); }
  .dot-safe { background: var(--safe); }

  /* Center 3D Spatial Architecture (Parts 2 & 4 side-by-side without boxes) */
  .spatial-core {
    display: grid;
    grid-template-columns: minmax(280px, 0.9fr) minmax(320px, 1.25fr);
    align-items: center;
    gap: 44px;
    transform-style: preserve-3d;
  }

  /* PART 2: 3D Gyroscope Orbital Dial & Cantilevered Calibration Needles */
  .orbital-sculpture {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    transform-style: preserve-3d;
  }

  .gyro-assembly {
    position: relative;
    width: 220px;
    height: 220px;
    display: flex;
    align-items: center;
    justify-content: center;
    transform-style: preserve-3d;
    margin-bottom: 20px;
  }

  .gyro-ring {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 1.2px solid rgba(25, 27, 30, 0.22);
    pointer-events: none;
  }

  .gyro-ring.r1 {
    border-color: rgba(25, 27, 30, 0.34);
  }

  .gyro-ring.r2 {
    inset: 16px;
    border-style: dashed;
    border-color: rgba(92, 107, 120, 0.48);
  }

  .gyro-ring.r3 {
    inset: 32px;
    border-color: rgba(25, 27, 30, 0.2);
  }

  .orbital-readout {
    text-align: center;
    z-index: 2;
  }

  .part-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--slate);
    margin-bottom: 4px;
  }

  .giant-score {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: clamp(44px, 4.8vw, 66px);
    line-height: 0.95;
    letter-spacing: -0.045em;
    color: var(--ink);
  }

  .verdict-title {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 13.5px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-top: 6px;
  }
  .verdict-title.toxic { color: var(--toxic); }
  .verdict-title.safe { color: var(--safe); }

  /* Cantilevered Dual-Model Calibration Tracks */
  .calibration-cantilever {
    width: 100%;
    max-width: 360px;
  }

  .cantilever-row {
    margin-bottom: 13px;
  }

  .cantilever-meta {
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 5px;
  }

  .cantilever-meta strong {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    color: var(--ink);
    font-size: 12px;
  }

  .cantilever-axis {
    position: relative;
    height: 3px;
    background: rgba(25, 27, 30, 0.14);
    width: 100%;
  }

  .cantilever-fill {
    position: absolute;
    left: 0;
    top: -1.5px;
    height: 6px;
    width: 0%;
    background: var(--ink);
  }

  /* PART 4: Diverging 3D Ink Horizon */
  .horizon-sculpture {
    display: flex;
    flex-direction: column;
    justify-content: center;
    border-left: 1px solid var(--hairline);
    padding-left: 38px;
    perspective: 1000px;
  }

  .utterance-specimen {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(1.05rem, 0.9rem + 0.8vw, 1.4rem);
    font-weight: 600;
    line-height: 1.42;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin-bottom: 18px;
    word-break: break-word;
    max-block-size: 148px;
    overflow-y: auto;
    overscroll-behavior: contain;
  }

  .horizon-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--hairline);
  }

  .horizon-legend {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--dim);
  }

  .horizon-rows {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .horizon-row {
    display: grid;
    grid-template-columns: 125px 1fr 120px;
    align-items: center;
    gap: 12px;
    padding: 5px 0;
    border-bottom: 1px dashed rgba(25, 27, 30, 0.09);
    transform-style: preserve-3d;
    cursor: default;
  }

  .horizon-ngram {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-weight: 500;
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .horizon-track {
    position: relative;
    height: 9px;
    background: rgba(25, 27, 30, 0.055);
    border-radius: 999px;
    overflow: hidden;
  }

  .horizon-centerline {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(25, 27, 30, 0.28);
  }

  .horizon-bar {
    position: absolute;
    top: 1px;
    bottom: 1px;
    border-radius: 999px;
  }

  .horizon-stat {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    text-align: right;
    white-space: nowrap;
  }
  .horizon-stat.pos { color: var(--toxic); font-weight: 500; }
  .horizon-stat.neg { color: var(--safe); font-weight: 500; }

  /* PART 3: Bottom 3D Levitating Lexical Token Stream */
  .lexical-ribbon {
    padding-top: 14px;
    border-top: 1px solid var(--hairline);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
  }

  .floating-tokens {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    flex-wrap: balance;
    max-block-size: 136px;
    overflow-y: auto;
    overscroll-behavior: contain;
    perspective: 900px;
  }

  .token-sculpture {
    display: inline-flex;
    align-items: baseline;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(25, 27, 30, 0.16);
    font-family: 'Manrope', sans-serif;
    font-weight: 600;
    font-size: 13px;
    color: var(--ink);
    box-shadow: 0 8px 18px -10px rgba(25, 27, 30, 0.22);
    transform-style: preserve-3d;
    cursor: pointer;
  }

  .token-sculpture.slang {
    border-color: var(--slate);
    background: rgba(92, 107, 120, 0.14);
  }

  .token-sculpture.toxic {
    border-color: var(--toxic);
    background: rgba(180, 60, 60, 0.12);
    color: var(--toxic);
  }

  .token-tag-sup {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    opacity: 0.78;
  }

  /* 3D Paper Tri-Fold Transition Stage */
  .paper-fold-stage {
    position: fixed;
    inset: 0;
    z-index: 999;
    pointer-events: none;
    perspective: 1800px;
    transform-style: preserve-3d;
    display: none;
  }

  .paper-fold-stage.active {
    display: block;
    pointer-events: auto;
  }

  .paper-packet {
    position: absolute;
    inset: 0;
    transform-style: preserve-3d;
    transform-origin: 50% 50%;
  }

  .paper-strip {
    position: absolute;
    left: 0;
    inline-size: 100%;
    block-size: 33.34vh;
    block-size: 33.34dvh;
    overflow: clip;
    background: var(--paper-top);
    backface-visibility: hidden;
    transform-style: preserve-3d;
    box-shadow: 0 18px 44px -12px rgba(25, 27, 30, 0.22);
  }

  .paper-strip.strip-top {
    top: 0;
    transform-origin: 50% 100%;
    border-bottom: 1px solid rgba(25, 27, 30, 0.14);
  }

  .paper-strip.strip-mid {
    top: 33.33vh;
    top: 33.33dvh;
    transform-origin: 50% 50%;
  }

  .paper-strip.strip-bot {
    top: 66.66vh;
    top: 66.66dvh;
    transform-origin: 50% 0%;
    border-top: 1px solid rgba(25, 27, 30, 0.14);
  }

  .strip-inner {
    position: absolute;
    left: 0;
    inline-size: 100%;
    block-size: 100vh;
    block-size: 100dvh;
    pointer-events: none;
  }

  .strip-top .strip-inner { top: 0; }
  .strip-mid .strip-inner { top: -33.33vh; top: -33.33dvh; }
  .strip-bot .strip-inner { top: -66.66vh; top: -66.66dvh; }

  .crease-shade {
    position: absolute;
    inset: 0;
    opacity: 0;
    pointer-events: none;
  }

  .strip-top .crease-shade {
    background: linear-gradient(180deg, rgba(25, 27, 30, 0.04) 0%, rgba(25, 27, 30, 0.42) 100%);
  }

  .strip-mid .crease-shade {
    background: linear-gradient(180deg, rgba(25, 27, 30, 0.34) 0%, rgba(25, 27, 30, 0.12) 50%, rgba(25, 27, 30, 0.34) 100%);
  }

  .strip-bot .crease-shade {
    background: linear-gradient(0deg, rgba(25, 27, 30, 0.04) 0%, rgba(25, 27, 30, 0.42) 100%);
  }

  /* Hero Entrance Keyframes */
  @keyframes softIn {
    from { opacity: 0; }
    to { opacity: 1; }
  }

  @keyframes kenburns {
    from { transform: scale3d(1, 1, 1); }
    to { transform: scale3d(1.04, 1.04, 1); }
  }

  @keyframes smoothRise {
    from {
      opacity: 0;
      transform: translate3d(0, 26px, 0);
    }
    to {
      opacity: 1;
      transform: translate3d(0, 0, 0);
    }
  }

  .rise {
    opacity: 0;
    will-change: transform, opacity;
    animation: smoothRise 0.85s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }

  @media (prefers-reduced-motion: reduce) {
    .rise, .art-img {
      animation: none !important;
      opacity: 1 !important;
      transform: none !important;
    }
  }

  @media (max-width: 860px) {
    nav { padding: 20px 24px; }
    .corner-left, .corner-right { display: none; }
    .compose-stage, .results-stage { padding: 12px 24px 32px; }
    .spatial-core { grid-template-columns: 1fr; gap: 28px; }
    .horizon-sculpture { border-left: none; padding-left: 0; border-top: 1px solid var(--hairline); padding-top: 20px; }
  }
</style>
</head>
<body>

  <!-- Z-INDEX 0: Off-White Gradient + Slate Radial Backdrop -->
  <div class="backdrop"></div>

  <!-- Z-INDEX 1: Masked 4px Radial Paper Grain -->
  <div class="grain"></div>

  <!-- Z-INDEX 2: Native Alpha Halftone Hands Centerpiece (Hero Only) -->
  <div class="art-wrap">
    <img
      class="art-img"
      width="1376"
      height="768"
      src="/ascend_alpha.png"
      onerror="this.onerror=null;this.src='https://zxdefgavgwfxastwmmjm.supabase.co/storage/v1/object/public/assets/ascend.png';"
      alt="Halftone illustration of two hands reaching toward center"
    >
  </div>

  <!-- Z-INDEX 3: Center Legibility Bloom -->
  <div class="art-glow"></div>

  <!-- 3D Origami / Tri-Fold Paper Transition Stage -->
  <div id="paperFoldStage" class="paper-fold-stage"></div>

  <!-- =======================================================================
       VIEW 1: UNTOUCHED 100VH HERO SECTION (No top nav links — Enter via CTA only)
       ======================================================================= -->
  <section id="view-hero" class="view-page active">
    <nav>
      <a class="brand rise" style="animation-delay: 0ms;">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="17 11 12 6 7 11"></polyline>
          <polyline points="17 18 12 13 7 18"></polyline>
        </svg>
        <span>SLANG.AI</span>
      </a>
    </nav>

    <main class="hero">
      <div class="kicker rise" style="animation-delay: 380ms;">SLANG INTELLIGENCE</div>

      <h1 id="hero-heading" tabindex="-1" class="rise" style="animation-delay: 480ms; outline: none;">
        <span class="line-light">Read beyond the surface,</span>
        <span class="line-bold">and decode true intent.</span>
      </h1>

      <p class="sub rise" style="animation-delay: 580ms;">
        A calibrated NLP practice for healthier digital spaces — separating gaming slang, negation, and friendly banter from genuine harm, one utterance at a time.
      </p>

      <button class="primary-cta rise" style="animation-delay: 680ms;" id="enterSpaceBtn" onclick="foldHeroToCompose()">
        <span>Enter the space</span>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <line x1="5" y1="12" x2="19" y2="12"></line>
          <polyline points="12 5 19 12 12 19"></polyline>
        </svg>
      </button>
    </main>

    <div class="corner-left rise" style="animation-delay: 780ms;">Clarity starts with context.</div>
  </section>

  <!-- =======================================================================
       VIEW 2: PART 1 — 3D EDITORIAL INPUT & DOCUMENT INGESTION STUDIO
       ======================================================================= -->
  <section id="view-compose" class="view-page">
    <nav>
      <a class="brand" onclick="goToView('hero')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="17 11 12 6 7 11"></polyline>
          <polyline points="17 18 12 13 7 18"></polyline>
        </svg>
        <span>SLANG.AI</span>
      </a>

      <ul class="nav-links">
        <li><a onclick="goToView('hero')">&larr; Back to Hero</a></li>
        <li><a class="active-link">01 · Input &amp; File Studio</a></li>
        <li><a onclick="triggerAnalyze()">02 · 3D Results &rarr;</a></li>
      </ul>

      <div style="width: 118px;"></div>
    </nav>

    <main class="compose-stage" id="composeStage">
      <div class="compose-monolith" id="composeMonolith">
        <div class="compose-header compose-anim">
          <div class="kicker" style="margin-bottom: 14px;">UTTERANCE &amp; PASSAGE INGESTION</div>
          <h2 id="compose-heading" tabindex="-1">Write a message or passage, <span>or attach a file.</span></h2>
        </div>

        <div class="editorial-well compose-anim">
          <div class="well-topline">
            <span id="sourceIndicator">DIRECT INPUT · ALL SENTENCES PREDICTED TOGETHER</span>
            <span id="lineCountIndicator">1 SENTENCE · 8 WORDS</span>
          </div>

          <textarea
            id="inputText"
            class="editorial-textarea"
            placeholder="Write one or multiple sentences here — the entire passage will be evaluated together as one prediction..."
          >gg ez noob stop feeding mid you idiot</textarea>

          <div class="ingestion-bar">
            <label class="drop-portal" id="dropPortal" for="fileInput">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
              <span class="drop-portal-text" id="fileLabelText">Drop or Attach Text Document</span>
              <span class="drop-portal-formats">.TXT · .CSV · .PDF</span>
              <input type="file" id="fileInput" accept=".csv,.txt,.pdf" style="display: none;">
            </label>

            <button class="stream-pill" type="button" onclick="clearComposer()">Clear Canvas</button>
          </div>
        </div>

        <div class="compose-footer compose-anim">
          <div class="preset-stream">
            <button class="stream-pill preset-anim" type="button" onclick="fillPreset('you are a complete idiot and nobody likes you')">Explicit Insult</button>
            <button class="stream-pill preset-anim" type="button" onclick="fillPreset('i respectfully disagree with your point today')">Polite Disagreement</button>
            <button class="stream-pill preset-anim" type="button" onclick="fillPreset('that new movie soundtrack was sick and insane')">Positive Slang</button>
            <button class="stream-pill preset-anim" type="button" onclick="fillMultiSentencePreset()">Multi-Sentence Passage</button>
          </div>

          <button class="primary-cta" type="button" id="launchAnalyzeBtn" onclick="triggerAnalyze()">
            <span>Analyze</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <line x1="5" y1="12" x2="19" y2="12"></line>
              <polyline points="12 5 19 12 12 19"></polyline>
            </svg>
          </button>
        </div>
      </div>
    </main>
  </section>

  <!-- =======================================================================
       VIEW 3: PARTS 2, 3 & 4 — SEPARATE 3D SPATIAL RESULTS PAGE
       ======================================================================= -->
  <section id="view-results" class="view-page">
    <nav style="padding-bottom: 12px;">
      <a class="brand" onclick="goToView('hero')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="17 11 12 6 7 11"></polyline>
          <polyline points="17 18 12 13 7 18"></polyline>
        </svg>
        <span>SLANG.AI</span>
      </a>

      <ul class="nav-links">
        <li><a onclick="goToView('hero')">Home</a></li>
        <li><a onclick="goToView('compose')">&larr; Edit Input / Upload File</a></li>
        <li><a class="active-link" id="results-heading" tabindex="-1" style="outline: none;">02 · 3D Spatial Analysis</a></li>
      </ul>

      <div style="width: 118px;"></div>
    </nav>

    <main class="results-stage" id="resultsStage">
      <!-- Top Unified Passage Summary Ribbon -->
      <div class="batch-ribbon">
        <div class="batch-meta">
          <span>SOURCE: <strong id="resSourceName">DIRECT INPUT</strong></span>
          <span>MODE: <strong id="resModeLabel">UNIFIED PASSAGE</strong></span>
          <span>SENTENCES: <strong id="resSentenceCount">1</strong></span>
          <span>WORDS: <strong id="resWordCount">8</strong></span>
        </div>

        <div class="line-carousel" id="lineCarousel" style="display: none;"></div>
      </div>

      <!-- Center 3D Spatial Architecture: Part 2 (Left) & Part 4 (Right) -->
      <div class="spatial-core" id="spatialCore">
        <!-- PART 02: 3D Gyroscope Orbital Sculpture & Cantilevered Needles -->
        <div class="orbital-sculpture">
          <div class="gyro-assembly" id="gyroAssembly">
            <div class="gyro-ring r1"></div>
            <div class="gyro-ring r2"></div>
            <div class="gyro-ring r3"></div>
            <div class="orbital-readout">
              <div class="part-tag">VERDICT</div>
              <div class="giant-score" id="resGiantScore">0.0%</div>
              <div class="verdict-title toxic" id="resVerdictTitle">Toxic / Hate Speech</div>
            </div>
          </div>

          <div class="calibration-cantilever">
            <div class="cantilever-row">
              <div class="cantilever-meta">
                <strong>Tuned Logistic Regression (C=8.0)</strong>
                <span id="resLrPct">0.0%</span>
              </div>
              <div class="cantilever-axis">
                <div class="cantilever-fill" id="resLrFill"></div>
              </div>
            </div>

            <div class="cantilever-row">
              <div class="cantilever-meta">
                <strong>Calibrated Linear SVM (C=1.5)</strong>
                <span id="resSvmPct">0.0%</span>
              </div>
              <div class="cantilever-axis">
                <div class="cantilever-fill" id="resSvmFill"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- Diverging 3D Ink Horizon (N-Gram Feature Contributions) -->
        <div class="horizon-sculpture">
          <div class="part-tag">INSPECTED UTTERANCE SPECIMEN</div>
          <div class="utterance-specimen" id="resSpecimenText">&ldquo;gg ez noob stop feeding mid you idiot&rdquo;</div>

          <div class="horizon-header">
            <span class="part-tag" style="margin: 0;">ACTIVE N-GRAM LOG-ODDS HORIZON (TF-IDF &times; &beta;<sub>j</sub>)</span>
            <span class="horizon-legend">&larr; NON-TOXIC (-&beta;) &nbsp;|&nbsp; TOXIC (+&beta;) &rarr;</span>
          </div>

          <div class="horizon-rows" id="resHorizonRows"></div>
        </div>
      </div>

      <!-- Bottom 3D Levitating Lexical Token Stream -->
      <div class="lexical-ribbon">
        <div>
          <div class="part-tag" style="margin-bottom: 0;">3D LEXICAL TOKEN STREAM</div>
        </div>

        <div class="floating-tokens" id="resTokenStream"></div>
      </div>
    </main>
  </section>

<script>
const PRECOMPUTED = __PRECOMPUTED_JSON__;
let currentBatch = null;
let activeItemIndex = 0;
let currentSourceName = "Direct Input";
let gyroLoopStarted = false;
let clientLexSets = null;

function getClientLexSets() {
  if (clientLexSets) return clientLexSets;
  const M = window.SLANG_AI_MODEL;
  if (!M) return null;
  clientLexSets = {
    slang: new Set(M.slang || []),
    toxic: new Set(M.toxic || []),
    game: new Set(M.game || [])
  };
  return clientLexSets;
}

function normalizeChatJS(text) {
  let s = String(text || "").toLowerCase().replace(/\[sepa\]/g, " ");
  s = s.replace(/\bwhat a slut\b/g, "was").replace(/\bca and t\b/g, "can not");
  s = s.replace(/\batomic number(?: 2)?\b/g, "he").replace(/\bhelium\b/g, "he").replace(/\biodin\b/g, "i");
  const cmap = [
    [/\bwon'?t\b/g, "will not"], [/\bcan'?t\b/g, "can not"],
    [/\bdon'?t\b/g, "do not"], [/\bdoesn'?t\b/g, "does not"],
    [/\bdidn'?t\b/g, "did not"], [/\bisn'?t\b/g, "is not"],
    [/\baren'?t\b/g, "are not"], [/\bwasn'?t\b/g, "was not"],
    [/\bweren'?t\b/g, "were not"], [/\bhaven'?t\b/g, "have not"],
    [/\bhasn'?t\b/g, "has not"], [/\bwouldn'?t\b/g, "would not"],
    [/\bcouldn'?t\b/g, "could not"], [/\bshouldn'?t\b/g, "should not"],
    [/\bi'?m\b/g, "i am"], [/\byou'?re\b/g, "you are"],
    [/\bwe'?re\b/g, "we are"], [/\bthey'?re\b/g, "they are"],
    [/\bit's\b/g, "it is"], [/\bthat'?s\b/g, "that is"]
  ];
  for (const [pat, rep] of cmap) s = s.replace(pat, rep);
  s = s.replace(/'/g, "");
  s = s.replace(/https?:\/\/\S+|www\.\S+/g, " ");
  s = s.replace(/\s+/g, " ").trim();
  return s;
}

function unifyPassage(raw) {
  return String(raw || "").replace(/\s+/g, " ").trim();
}

function countPassageStats(raw) {
  const unified = unifyPassage(raw);
  if (!unified) return { sentences: 0, words: 0 };
  const sentences = unified.split(/[.!?]+(?:\s+|$)/).map(s => s.trim()).filter(Boolean);
  const words = unified.match(/\S+/g) || [];
  return {
    sentences: Math.max(sentences.length, 1),
    words: words.length
  };
}

function scoreSingleInBrowser(text) {
  const M = window.SLANG_AI_MODEL;
  const norm = normalizeChatJS(text);
  if (!norm || !M) {
    return {
      text: text,
      normalized: norm,
      lr_toxic_prob: 0.0,
      lr_non_toxic_prob: 1.0,
      svm_toxic_prob: 0.0,
      prediction: "Non-Toxic",
      is_toxic: false,
      tokens: [],
      feature_contributions: []
    };
  }

  const lex = getClientLexSets();
  const rawTokens = norm.match(/[a-z0-9']+/g) || [];
  const taggedTokens = rawTokens.map(tok => {
    const tags = [];
    if (lex.slang.has(tok)) tags.push("Slang · S");
    if (lex.toxic.has(tok)) tags.push("Toxic Lexicon · T");
    if (lex.game.has(tok)) tags.push("Game Term · D/C");
    return { token: tok, tags };
  });

  // Match scikit-learn TfidfVectorizer(token_pattern=r"(?u)\b[a-z]{2,}\b", ngram_range=(1,3), sublinear_tf=True)
  const words = norm.match(/\b[a-z]{2,}\b/g) || [];
  const counts = new Map();
  for (let i = 0; i < words.length; i++) {
    const u = words[i];
    if (M.vocab[u]) counts.set(u, (counts.get(u) || 0) + 1);
    if (i + 1 < words.length) {
      const b = u + " " + words[i + 1];
      if (M.vocab[b]) counts.set(b, (counts.get(b) || 0) + 1);
    }
    if (i + 2 < words.length) {
      const t = u + " " + words[i + 1] + " " + words[i + 2];
      if (M.vocab[t]) counts.set(t, (counts.get(t) || 0) + 1);
    }
  }

  let sqNorm = 0;
  const rawVec = [];
  counts.forEach((cnt, term) => {
    const entry = M.vocab[term];
    const val = (1.0 + Math.log(cnt)) * entry[0];
    sqNorm += val * val;
    rawVec.push({ term, val, lrW: entry[1], svmW: entry[2] });
  });

  const l2 = sqNorm > 0 ? Math.sqrt(sqNorm) : 1.0;
  let lrLogit = M.lr_intercept;
  let svmLogit = M.svm_intercept;
  const nActive = Math.max(rawVec.length, 1);
  const interceptShare = M.lr_intercept / nActive;
  const contribs = [];

  rawVec.forEach(item => {
    const tfidfVal = item.val / l2;
    lrLogit += tfidfVal * item.lrW;
    svmLogit += tfidfVal * item.svmW;
    const netImpact = (tfidfVal * item.lrW) + interceptShare;
    const netWeight = item.lrW + M.lr_intercept;
    contribs.push({
      ngram: item.term,
      tfidf: Number(tfidfVal.toFixed(3)),
      weight: Number(netWeight.toFixed(3)),
      impact: Number(netImpact.toFixed(4))
    });
  });

  contribs.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const lrProb = 1.0 / (1.0 + Math.exp(-lrLogit));
  const svmProb = 1.0 / (1.0 + Math.exp(-svmLogit));

  return {
    text: text,
    normalized: norm,
    lr_toxic_prob: Number(lrProb.toFixed(4)),
    lr_non_toxic_prob: Number((1.0 - lrProb).toFixed(4)),
    svm_toxic_prob: Number(svmProb.toFixed(4)),
    prediction: lrProb >= 0.5 ? "Toxic / Hate Speech" : "Non-Toxic",
    is_toxic: lrProb >= 0.5,
    tokens: taggedTokens,
    feature_contributions: contribs.slice(0, 8)
  };
}

function scoreUnifiedInBrowser(rawText, sourceName) {
  let unified = unifyPassage(rawText);
  if (!unified) unified = "gg ez noob stop feeding mid";
  const stats = countPassageStats(unified);
  const item = window.SLANG_AI_MODEL
    ? scoreSingleInBrowser(unified)
    : (PRECOMPUTED[unified] || scoreSingleInBrowser(unified));
  return {
    source_name: sourceName || "Direct Input",
    total_found: 1,
    analyzed_count: 1,
    sentence_count: stats.sentences,
    word_count: stats.words,
    toxic_count: item.is_toxic ? 1 : 0,
    safe_count: item.is_toxic ? 0 : 1,
    mean_toxic_prob: item.lr_toxic_prob,
    items: [item]
  };
}

function startGyroAnimeLoops() {
  if (gyroLoopStarted || typeof anime === 'undefined') return;
  gyroLoopStarted = true;
  anime({
    targets: '.gyro-ring.r1',
    rotateX: [62, 62],
    rotateY: [14, 14],
    rotateZ: [0, 360],
    duration: 12000,
    easing: 'linear',
    loop: true
  });
  anime({
    targets: '.gyro-ring.r2',
    rotateX: [-50, -50],
    rotateY: [32, 32],
    rotateZ: [360, 0],
    duration: 16000,
    easing: 'linear',
    loop: true
  });
  anime({
    targets: '.gyro-ring.r3',
    rotateX: [26, 26],
    rotateY: [-60, -60],
    rotateZ: [0, 360],
    duration: 20000,
    easing: 'linear',
    loop: true
  });
}

function animateComposeEntrance() {
  if (typeof anime === 'undefined') return;
  anime.remove('.compose-anim, .preset-anim');
  anime.timeline({ easing: 'spring(1, 82, 13, 0)' })
    .add({
      targets: '.compose-anim',
      opacity: [0, 1],
      translateY: [38, 0],
      rotateX: [14, 0],
      delay: anime.stagger(80)
    })
    .add({
      targets: '.preset-anim',
      opacity: [0, 1],
      translateY: [18, 0],
      scale: [0.9, 1],
      delay: anime.stagger(45)
    }, '-=650');
}

function animateResultsEntrance() {
  if (typeof anime === 'undefined') return;
  startGyroAnimeLoops();

  anime({
    targets: '#gyroAssembly',
    scale: [0.72, 1],
    rotateY: [-35, 0],
    opacity: [0, 1],
    easing: 'spring(1, 78, 11, 0)'
  });

  anime({
    targets: '#resSpecimenText',
    opacity: [0, 1],
    translateX: [26, 0],
    rotateY: [12, 0],
    easing: 'spring(1, 82, 12, 0)'
  });

  anime({
    targets: '.horizon-row',
    opacity: [0, 1],
    translateX: [-28, 0],
    rotateX: [30, 0],
    delay: anime.stagger(55),
    easing: 'spring(1, 85, 12, 0)'
  });

  anime({
    targets: '.token-sculpture',
    opacity: [0, 1],
    translateY: [28, 0],
    rotateX: [45, 8],
    scale: [0.78, 1],
    delay: anime.stagger(45, { from: 'center' }),
    easing: 'spring(1, 75, 11, 0)'
  });
}

function bindToken3DHover(el) {
  if (typeof anime === 'undefined') return;
  el.addEventListener('mouseenter', () => {
    anime.remove(el);
    anime({
      targets: el,
      translateY: -7,
      translateZ: 28,
      rotateX: -6,
      scale: 1.08,
      easing: 'spring(1, 90, 10, 0)'
    });
  });
  el.addEventListener('mouseleave', () => {
    anime.remove(el);
    anime({
      targets: el,
      translateY: 0,
      translateZ: 0,
      rotateX: 8,
      scale: 1.0,
      easing: 'spring(1, 80, 12, 0)'
    });
  });
}

function bindHorizon3DHover(el) {
  if (typeof anime === 'undefined') return;
  el.addEventListener('mouseenter', () => {
    anime.remove(el);
    anime({
      targets: el,
      translateX: 10,
      translateZ: 18,
      scale: 1.015,
      easing: 'spring(1, 90, 11, 0)'
    });
  });
  el.addEventListener('mouseleave', () => {
    anime.remove(el);
    anime({
      targets: el,
      translateX: 0,
      translateZ: 0,
      scale: 1.0,
      easing: 'spring(1, 80, 12, 0)'
    });
  });
}

function updateLineCounter() {
  const stats = countPassageStats(document.getElementById('inputText').value);
  const sLabel = stats.sentences === 1 ? 'SENTENCE' : 'SENTENCES';
  const wLabel = stats.words === 1 ? 'WORD' : 'WORDS';
  document.getElementById('lineCountIndicator').textContent =
    `${stats.sentences} ${sLabel} · ${stats.words} ${wLabel}`;
}

document.getElementById('inputText').addEventListener('input', () => {
  currentSourceName = "Direct Input";
  document.getElementById('sourceIndicator').textContent = "DIRECT INPUT · ALL SENTENCES PREDICTED TOGETHER";
  updateLineCounter();
});

function applyViewSwitch(targetView) {
  document.querySelectorAll('.view-page').forEach(el => el.classList.remove('active'));
  const targetEl = document.getElementById('view-' + targetView);
  if (targetEl) targetEl.classList.add('active');
  if (targetView === 'hero') {
    document.body.classList.remove('on-subpage');
  } else {
    document.body.classList.add('on-subpage');
  }
  if (targetView === 'compose') {
    animateComposeEntrance();
  } else if (targetView === 'results') {
    animateResultsEntrance();
  }
}

function routeFocusForView(targetView) {
  const map = {
    hero: 'hero-heading',
    compose: 'compose-heading',
    results: 'results-heading'
  };
  const el = document.getElementById(map[targetView]);
  if (el) el.focus();
}

function buildHeroPaperSlices() {
  const stage = document.getElementById('paperFoldStage');
  stage.innerHTML = '';
  const packet = document.createElement('div');
  packet.className = 'paper-packet';

  ['strip-top', 'strip-mid', 'strip-bot'].forEach((cls) => {
    const strip = document.createElement('div');
    strip.className = 'paper-strip ' + cls;

    const inner = document.createElement('div');
    inner.className = 'strip-inner';

    // Clone backdrop, grain, halftone art, glow, and hero view into each slice
    ['.backdrop', '.grain', '.art-wrap', '.art-glow', '#view-hero'].forEach((sel) => {
      const orig = document.querySelector(sel);
      if (!orig) return;
      const clone = orig.cloneNode(true);
      clone.removeAttribute('id');
      clone.querySelectorAll('[id]').forEach(n => n.removeAttribute('id'));
      if (!clone.classList.contains('view-page')) {
        clone.style.position = 'absolute';
      }
      clone.querySelectorAll('.rise, .art-img').forEach(n => {
        n.style.animation = 'none';
        n.style.opacity = '1';
        n.style.transform = 'none';
      });
      if (clone.classList.contains('view-page')) {
        clone.style.display = 'flex';
      }
      inner.appendChild(clone);
    });

    const shade = document.createElement('div');
    shade.className = 'crease-shade';
    strip.appendChild(inner);
    strip.appendChild(shade);
    packet.appendChild(strip);
  });

  stage.appendChild(packet);
}

let isFolding = false;

function foldHeroToCompose() {
  if (isFolding) return;
  if (typeof anime === 'undefined' || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    goToView('compose');
    return;
  }

  isFolding = true;
  const stage = document.getElementById('paperFoldStage');
  buildHeroPaperSlices();
  stage.classList.add('active');

  applyViewSwitch('compose');
  const monolith = document.getElementById('composeMonolith');
  anime.set(monolith, { opacity: 0, scale: 0.9, rotateX: -28, translateY: 40 });

  const tl = anime.timeline({
    complete: () => {
      stage.classList.remove('active');
      stage.innerHTML = '';
      isFolding = false;
      routeFocusForView('compose');
    }
  });

  tl.add({
    targets: '.paper-strip.strip-top',
    rotateX: [0, -82],
    translateZ: [0, 30],
    duration: 560,
    easing: 'cubicBezier(0.4, 0.0, 0.2, 1)'
  }, 0)
  .add({
    targets: '.paper-strip.strip-bot',
    rotateX: [0, 82],
    translateZ: [0, 30],
    duration: 560,
    easing: 'cubicBezier(0.4, 0.0, 0.2, 1)'
  }, 0)
  .add({
    targets: '.paper-strip.strip-mid',
    scale: [1, 0.92],
    translateZ: [0, -50],
    duration: 560,
    easing: 'cubicBezier(0.4, 0.0, 0.2, 1)'
  }, 0)
  .add({
    targets: '.crease-shade',
    opacity: [0, 1],
    duration: 480,
    easing: 'linear'
  }, 0)
  .add({
    targets: '.paper-packet',
    rotateX: [0, 48],
    rotateZ: [0, -5],
    scale: [1, 0.62],
    translateY: [0, -140],
    opacity: [1, 0],
    duration: 480,
    easing: 'cubicBezier(0.32, 0, 0.67, 0)'
  }, 340)
  .add({
    targets: monolith,
    opacity: [0, 1],
    scale: [0.9, 1],
    rotateX: [-28, 0],
    translateY: [40, 0],
    duration: 720,
    easing: 'spring(1, 80, 13, 0)'
  }, 440);
}

function goToView(targetView) {
  if (typeof document.startViewTransition === 'function') {
    try {
      const transition = document.startViewTransition(() => applyViewSwitch(targetView));
      if (transition && transition.finished) {
        transition.finished.finally(() => routeFocusForView(targetView));
      }
      return;
    } catch (err) {}
  }
  applyViewSwitch(targetView);
  routeFocusForView(targetView);
}

function loadPresetAndCompose(text) {
  document.getElementById('inputText').value = text;
  currentSourceName = "Preset Sample";
  updateLineCounter();
  goToView('compose');
}

function fillPreset(text) {
  document.getElementById('inputText').value = text;
  currentSourceName = "Preset Passage";
  document.getElementById('sourceIndicator').textContent = "PRESET LOADED · ALL SENTENCES PREDICTED TOGETHER";
  updateLineCounter();
  if (typeof anime !== 'undefined') {
    anime({
      targets: '.editorial-well',
      scale: [0.985, 1],
      easing: 'spring(1, 90, 12, 0)'
    });
  }
}

function fillMultiSentencePreset() {
  const multi = [
    "I didn't think the new update would work at first.",
    "Honestly though, that soundtrack was sick and wasn't bad at all.",
    "Thank you so much for helping me today, my friend!"
  ].join("\n");
  fillPreset(multi);
}

function clearComposer() {
  document.getElementById('inputText').value = '';
  currentSourceName = "Direct Input";
  document.getElementById('sourceIndicator').textContent = "DIRECT INPUT · ALL SENTENCES PREDICTED TOGETHER";
  document.getElementById('fileLabelText').textContent = "Drop or Attach Text Document";
  updateLineCounter();
}

// File Upload & Drag-and-Drop (.CSV, .TXT, .PDF)
const dropPortal = document.getElementById('dropPortal');
const fileInput = document.getElementById('fileInput');

['dragenter', 'dragover'].forEach(evt => {
  dropPortal.addEventListener(evt, (e) => {
    e.preventDefault();
    dropPortal.classList.add('dragover');
  });
});
['dragleave', 'drop'].forEach(evt => {
  dropPortal.addEventListener(evt, (e) => {
    e.preventDefault();
    dropPortal.classList.remove('dragover');
  });
});
dropPortal.addEventListener('drop', (e) => {
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) handleUploadedFile(file);
});
fileInput.addEventListener('change', (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) handleUploadedFile(file);
});

async function handleUploadedFile(file) {
  document.getElementById('fileLabelText').textContent = `Extracting ${file.name}...`;
  try {
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    const b64 = btoa(binary);

    const resp = await fetch('/api/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, content_b64: b64 })
    });
    if (!resp.ok) throw new Error('Static mode fallback');
    const data = await resp.json();
    currentSourceName = file.name;
    document.getElementById('fileLabelText').textContent = `${file.name} loaded`;
    document.getElementById('sourceIndicator').textContent = `FILE INGESTED (${file.name.toUpperCase()}) · PREDICTED TOGETHER`;
    document.getElementById('inputText').value = data.lines.join("\n");
    updateLineCounter();
  } catch (err) {
    const textContent = await file.text();
    let extracted = [];
    if (file.name.toLowerCase().endsWith('.csv')) {
      const rows = textContent.split(/\r?\n/).filter(Boolean).map(r => {
        const m = r.match(/^"([^"]+)"|^([^,]+)/);
        return m ? (m[1] || m[2] || '').trim() : r.trim();
      });
      extracted = rows.slice(1).filter(Boolean);
    } else if (file.name.toLowerCase().endsWith('.pdf')) {
      const matches = textContent.match(/\(([^\(\)]{3,200})\)/g) || [];
      extracted = matches.map(m => m.slice(1, -1).trim()).filter(s => /[A-Za-z]{3}/.test(s));
    } else {
      extracted = textContent.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
    }
    extracted = extracted.slice(0, 200);
    currentSourceName = file.name;
    document.getElementById('fileLabelText').textContent = `${file.name} loaded`;
    document.getElementById('sourceIndicator').textContent = `FILE INGESTED (${file.name.toUpperCase()}) · PREDICTED TOGETHER`;
    document.getElementById('inputText').value = extracted.join("\n");
    updateLineCounter();
  }
}

async function triggerAnalyze() {
  const rawValue = document.getElementById('inputText').value;
  const unified = unifyPassage(rawValue);
  if (window.SLANG_AI_MODEL) {
    currentBatch = scoreUnifiedInBrowser(unified, currentSourceName);
    activeItemIndex = 0;
    renderBatchResults();
    goToView('results');
    return;
  }

  const btn = document.getElementById('launchAnalyzeBtn');
  const span = btn.querySelector('span');
  const origText = span.textContent;
  span.textContent = 'Analyzing...';

  try {
    const resp = await fetch('/api/analyze_batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lines: [unified], source_name: currentSourceName })
    });
    currentBatch = await resp.json();
    activeItemIndex = 0;
    renderBatchResults();
    goToView('results');
  } finally {
    span.textContent = origText;
  }
}

function renderBatchResults() {
  if (!currentBatch || !currentBatch.items || !currentBatch.items.length) return;
  const item = currentBatch.items[0];
  const stats = countPassageStats(item.text);
  document.getElementById('resSourceName').textContent = currentBatch.source_name;
  document.getElementById('resSentenceCount').textContent = currentBatch.sentence_count || stats.sentences;
  document.getElementById('resWordCount').textContent = currentBatch.word_count || stats.words;
  renderSingleItem(item);
}

function renderSingleItem(item) {
  const carousel = document.getElementById('lineCarousel');
  carousel.innerHTML = '';
  carousel.style.display = 'none';

  const lrTarget = item.lr_toxic_prob * 100;
  const svmTarget = item.svm_toxic_prob * 100;

  const vTitle = document.getElementById('resVerdictTitle');
  vTitle.textContent = item.prediction;
  vTitle.className = 'verdict-title ' + (item.is_toxic ? 'toxic' : 'safe');

  const lrFill = document.getElementById('resLrFill');
  lrFill.style.backgroundColor = item.is_toxic ? 'var(--toxic)' : 'var(--safe)';

  const svmFill = document.getElementById('resSvmFill');
  svmFill.style.backgroundColor = item.svm_toxic_prob >= 0.5 ? 'var(--toxic)' : 'var(--safe)';

  if (typeof anime !== 'undefined') {
    const counter = { lr: 0, svm: 0 };
    anime({
      targets: counter,
      lr: lrTarget,
      svm: svmTarget,
      duration: 950,
      easing: 'easeOutExpo',
      update: () => {
        const lrStr = counter.lr.toFixed(1) + '%';
        const svmStr = counter.svm.toFixed(1) + '%';
        document.getElementById('resGiantScore').textContent = lrStr;
        document.getElementById('resLrPct').textContent = lrStr;
        document.getElementById('resSvmPct').textContent = svmStr;
      }
    });
    anime({
      targets: lrFill,
      width: lrTarget.toFixed(1) + '%',
      easing: 'spring(1, 80, 13, 0)'
    });
    anime({
      targets: svmFill,
      width: svmTarget.toFixed(1) + '%',
      easing: 'spring(1, 80, 13, 0)'
    });
  } else {
    document.getElementById('resGiantScore').textContent = lrTarget.toFixed(1) + '%';
    document.getElementById('resLrPct').textContent = lrTarget.toFixed(1) + '%';
    document.getElementById('resSvmPct').textContent = svmTarget.toFixed(1) + '%';
    lrFill.style.width = lrTarget.toFixed(1) + '%';
    svmFill.style.width = svmTarget.toFixed(1) + '%';
  }

  document.getElementById('resSpecimenText').textContent = `“${item.text}”`;

  const horizonContainer = document.getElementById('resHorizonRows');
  horizonContainer.innerHTML = '';
  const contribs = item.feature_contributions || [];
  if (contribs.length === 0) {
    horizonContainer.innerHTML = '<div style="font-family:IBM Plex Mono,monospace;font-size:12px;color:var(--dim);padding:12px 0;">No active n-gram weights triggered in vocabulary.</div>';
  } else {
    const maxImpact = Math.max(...contribs.map(c => Math.abs(c.impact)), 0.5);
    contribs.forEach((c) => {
      const row = document.createElement('div');
      row.className = 'horizon-row';
      const isPos = c.impact >= 0;
      const halfWidthPct = Math.min(48, (Math.abs(c.impact) / maxImpact) * 48);
      const leftPct = isPos ? 50 : (50 - halfWidthPct);
      const color = isPos ? 'var(--toxic)' : 'var(--safe)';

      row.innerHTML = `
        <div class="horizon-ngram">${c.ngram}</div>
        <div class="horizon-track">
          <div class="horizon-centerline"></div>
          <div class="horizon-bar" data-left="${leftPct}" data-width="${halfWidthPct}" style="left:50%; width:0%; background:${color};"></div>
        </div>
        <div class="horizon-stat ${isPos ? 'pos' : 'neg'}">
          ${c.impact > 0 ? '+' + c.impact : c.impact} (&beta;=${c.weight > 0 ? '+' + c.weight : c.weight})
        </div>
      `;
      bindHorizon3DHover(row);
      horizonContainer.appendChild(row);
    });

    if (typeof anime !== 'undefined') {
      document.querySelectorAll('.horizon-bar').forEach((bar, bIdx) => {
        anime({
          targets: bar,
          left: bar.getAttribute('data-left') + '%',
          width: bar.getAttribute('data-width') + '%',
          delay: bIdx * 55,
          easing: 'spring(1, 80, 12, 0)'
        });
      });
    }
  }

  const tokStream = document.getElementById('resTokenStream');
  tokStream.innerHTML = '';
  const tokens = item.tokens || [];
  if (tokens.length === 0) {
    tokStream.innerHTML = '<span style="font-family:IBM Plex Mono,monospace;font-size:12px;color:var(--dim);">No tokens parsed.</span>';
  } else {
    tokens.forEach((t) => {
      const pill = document.createElement('div');
      let cls = 'token-sculpture';
      if (t.tags.some(tag => tag.includes('Toxic'))) cls += ' toxic';
      else if (t.tags.some(tag => tag.includes('Slang'))) cls += ' slang';
      pill.className = cls;
      const tagText = t.tags.length ? `<span class="token-tag-sup">${t.tags.join(' · ')}</span>` : '';
      pill.innerHTML = `<span>${t.token}</span>${tagText}`;
      bindToken3DHover(pill);
      tokStream.appendChild(pill);
    });
  }
}

updateLineCounter();
</script>
</body>
</html>
"""

HTML_PAGE = HTML_TEMPLATE.replace("__PRECOMPUTED_JSON__", json.dumps(PRECOMPUTED_PRESETS))


class DemoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            qs = parse_qs(parsed.query)
            text = qs.get("text", [""])[0]
            payload = json.dumps(score_single_dict(text)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == "/anime.min.js" and ANIME_JS_PATH.exists():
            payload = ANIME_JS_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == "/model_weights.js" and MODEL_JS_PATH.exists():
            payload = MODEL_JS_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == "/ascend_alpha.png" and IMAGE_ALPHA_PATH.exists():
            payload = IMAGE_ALPHA_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == "/ascend.png" and IMAGE_RAW_PATH.exists():
            payload = IMAGE_RAW_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            payload = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(body.decode("utf-8"))

        if parsed.path == "/api/analyze_batch":
            lines = data.get("lines", [])
            source_name = data.get("source_name", "Direct Input")
            result = score_batch(lines, source_name)
            payload = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif parsed.path == "/api/upload":
            filename = data.get("filename", "uploaded.txt")
            raw_bytes = base64.b64decode(data.get("content_b64", ""))
            lines = extract_lines_from_file(filename, raw_bytes)
            payload = json.dumps({"filename": filename, "lines": lines[:200]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return


def main():
    import os
    static_html = (
        HTML_PAGE.replace('src="/ascend_alpha.png"', 'src="ascend_alpha.png"')
        .replace('src="/anime.min.js"', 'src="anime.min.js"')
        .replace('src="/model_weights.js"', 'src="model_weights.js"')
    )
    (CODE_DIR / "index.html").write_text(static_html, encoding="utf-8")
    pub_dir = CODE_DIR / "publish_static"
    if pub_dir.exists():
        (pub_dir / "index.html").write_text(static_html, encoding="utf-8")
    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "0.0.0.0")
    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"SLANG.AI Anime.js 3D Spatial Editorial Demo running at http://127.0.0.1:{port} (listening on {host}:{port})")
    server.serve_forever()


if __name__ == "__main__":
    main()

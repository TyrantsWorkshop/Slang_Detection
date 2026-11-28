"""Score a message using a trained CONDA toxicity model and inspect slang/lexicon tokens."""
import argparse
import re
from pathlib import Path

import joblib
import pandas as pd

from train import normalize_chat


def load_lexicons(lexicon_path: Path):
    if not lexicon_path.exists():
        return set(), set(), set()
    df = pd.read_csv(lexicon_path)
    slang = set(df["S"].dropna().astype(str).str.lower().str.strip()) if "S" in df else set()
    toxic = set(df["T"].dropna().astype(str).str.lower().str.strip()) if "T" in df else set()
    game = (
        (set(df["D"].dropna().astype(str).str.lower().str.strip()) if "D" in df else set())
        | (set(df["C"].dropna().astype(str).str.lower().str.strip()) if "C" in df else set())
    )
    return slang, toxic, game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Chat message to score")
    parser.add_argument("--model", default="work/conda_toxicity/artifacts/toxicity_model_logistic_hatespeech.joblib")
    parser.add_argument("--lexicon", default="work/conda_toxicity/lexicon_refined_1209.csv")
    args = parser.parse_args()
    text = args.text or input("Chat message: ")
    norm = normalize_chat(text)
    model = joblib.load(Path(args.model))
    score = float(model.predict_proba([norm])[0, 1])

    tokens = re.findall(r"[a-z0-9']+", norm)
    slang_lex, toxic_lex, game_lex = load_lexicons(Path(args.lexicon))
    slang_hits = [t for t in tokens if t in slang_lex]
    toxic_hits = [t for t in tokens if t in toxic_lex]
    game_hits = [t for t in tokens if t in game_lex]

    print(f"Message: {text}")
    print(f"Toxicity probability: {score:.3f}")
    print("Prediction:", "toxic" if score >= 0.5 else "non-toxic")
    if slang_lex or toxic_lex:
        print(f"Slang tokens (S): {', '.join(slang_hits) if slang_hits else 'none'}")
        print(f"Toxic lexicon tokens (T): {', '.join(toxic_hits) if toxic_hits else 'none'}")
        print(f"Game/Hero tokens (D/C): {', '.join(game_hits) if game_hits else 'none'}")


if __name__ == "__main__":
    main()


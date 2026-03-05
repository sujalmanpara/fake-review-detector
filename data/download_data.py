"""Download and preprocess fake review datasets."""
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_reviews.csv")


def download_huggingface_dataset():
    """Try downloading from HuggingFace."""
    try:
        from datasets import load_dataset
        print("[*] Downloading from HuggingFace: theArijitDas/Fake-Reviews-Dataset...")
        ds = load_dataset("theArijitDas/Fake-Reviews-Dataset", split="train")
        df = ds.to_pandas()
        print(f"[+] Downloaded {len(df)} reviews from HuggingFace")
        return df
    except Exception as e:
        print(f"[!] HuggingFace download failed: {e}")
        return None


def generate_synthetic_dataset(n=20000):
    """Generate synthetic labeled reviews as fallback."""
    print(f"[*] Generating {n} synthetic reviews...")
    np.random.seed(42)

    fake_templates = [
        "This is the best product ever! I love it so much! Amazing quality!!!",
        "Absolutely wonderful! Best purchase I ever made! Highly recommend to everyone!",
        "Great product great quality great price great everything!!! Buy it now!!!",
        "I bought this and it changed my life! Everyone needs this! 5 stars!!!",
        "Perfect! Just perfect! Nothing bad to say! The best the best the best!",
        "WOW! This product is INCREDIBLE! I can't believe how AMAZING it is!",
        "Best thing I ever bought! My whole family loves it! Buy buy buy!",
        "This product is so good I bought 10 more! Absolutely fantastic!!!",
        "I never write reviews but this product made me! It's THAT good!!!",
        "Changed my life completely! Must have product! Order yours today!",
    ]

    real_templates = [
        "The product works as described. Battery life is about 6 hours, which is decent for the price point. The build quality feels solid.",
        "I've been using this for 3 months now. The stitching on the left side started fraying after week 2, but customer service sent a replacement.",
        "It's okay for what you pay. The color was slightly different from the photos - more of a navy than the royal blue shown. Material is comfortable though.",
        "Decent product overall. Setup took about 30 minutes following the instructions. The wifi connectivity drops occasionally but reconnects quickly.",
        "Good value for money. I compared this with the Samsung version and while it lacks some features, the core functionality works well. Screen could be brighter.",
        "Works fine for basic use. I use it mainly for reading and light browsing. Don't expect gaming performance at this price. The speakers are tinny.",
        "Received it in good condition. The size is exactly as listed - 8x10 inches. It fits perfectly in my kitchen. Easy to clean with a damp cloth.",
        "Third time buying this brand. Quality has been consistent. This model has an improved clasp compared to the previous version. Comfortable for all-day wear.",
        "Not bad, not great. The suction power is adequate for hardwood floors but struggles with thick carpet. Noise level is moderate. Filter is easy to replace.",
        "Solid purchase. I've had it for about 6 weeks. The timer function is useful. Only complaint is the power cord could be longer - it's about 4 feet.",
    ]

    reviews = []
    labels = []

    for i in range(n):
        if i < n // 2:
            # Fake reviews - add variation
            base = np.random.choice(fake_templates)
            words = base.split()
            # Random word drops and additions for variety
            if np.random.random() > 0.3:
                idx = np.random.randint(0, len(words))
                filler = np.random.choice(["amazing", "great", "wonderful", "incredible", "fantastic", "awesome", "perfect", "love"])
                words.insert(idx, filler)
            reviews.append(" ".join(words))
            labels.append("CG")  # Computer Generated / Fake
        else:
            # Real reviews - add variation
            base = np.random.choice(real_templates)
            words = base.split()
            if np.random.random() > 0.5:
                # Slight modifications
                idx = np.random.randint(0, max(1, len(words) - 1))
                words[idx] = np.random.choice(["the", "a", "this", "that", "my", "our"])
            reviews.append(" ".join(words))
            labels.append("OR")  # Original / Real

    df = pd.DataFrame({"text": reviews, "label": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[+] Generated {len(df)} synthetic reviews ({(df['label']=='CG').sum()} fake, {(df['label']=='OR').sum()} real)")
    return df


def preprocess(df):
    """Clean and preprocess the dataset."""
    print("[*] Preprocessing...")

    # Identify text and label columns
    text_col = None
    label_col = None

    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("text", "text_", "review", "review_text", "content"):
            text_col = col
        if cl in ("label", "label_", "fake", "class", "category"):
            label_col = col

    if text_col is None:
        # Try first string column
        for col in df.columns:
            if df[col].dtype == object and df[col].str.len().mean() > 50:
                text_col = col
                break
    if label_col is None:
        for col in df.columns:
            if col != text_col and df[col].nunique() <= 5:
                label_col = col
                break

    if text_col is None or label_col is None:
        print(f"[!] Could not identify columns. Available: {list(df.columns)}")
        print(f"    Dtypes: {df.dtypes.to_dict()}")
        raise ValueError("Cannot identify text and label columns")

    print(f"[*] Using text_col='{text_col}', label_col='{label_col}'")

    df = df[[text_col, label_col]].copy()
    df.columns = ["text", "label"]

    # Drop nulls
    before = len(df)
    df = df.dropna()
    print(f"[*] Dropped {before - len(df)} null rows")

    # Normalize labels to binary: 1=fake, 0=real
    unique_labels = df["label"].unique()
    print(f"[*] Unique labels: {unique_labels}")

    label_map = {}
    for lbl in unique_labels:
        lbl_str = str(lbl).strip().upper()
        if lbl_str in ("CG", "FAKE", "1", "SPAM", "DECEPTIVE"):
            label_map[lbl] = 1
        elif lbl_str in ("OR", "REAL", "0", "HAM", "TRUTHFUL", "GENUINE"):
            label_map[lbl] = 0
        else:
            print(f"[!] Unknown label '{lbl}', mapping to 0 (real)")
            label_map[lbl] = 0

    df["label"] = df["label"].map(label_map)

    # Balance classes
    min_class = df["label"].value_counts().min()
    df_balanced = pd.concat([
        df[df["label"] == 0].sample(min_class, random_state=42),
        df[df["label"] == 1].sample(min_class, random_state=42),
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"[+] Balanced dataset: {len(df_balanced)} reviews ({(df_balanced['label']==1).sum()} fake, {(df_balanced['label']==0).sum()} real)")
    return df_balanced


def main():
    # Try HuggingFace first
    df = download_huggingface_dataset()

    # Fallback to synthetic
    if df is None:
        df = generate_synthetic_dataset()

    # Preprocess
    df = preprocess(df)

    # Save
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"[+] Saved to {OUTPUT_PATH} ({len(df)} rows)")


if __name__ == "__main__":
    main()

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocess import NSL_KDD_COLUMNS, audit_and_process

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    report = [
        "# Week 02 — Preprocessing & Leakage Audit",
        "",
        "Encoders (`OneHotEncoder(handle_unknown='ignore')`) and scalers (`StandardScaler`) are fit strictly on training splits.",
        "",
    ]

    # --- NSL-KDD ---
    nsl_train_path = RAW_DIR / "nsl_kdd" / "KDDTrain+.txt"
    nsl_test_path = RAW_DIR / "nsl_kdd" / "KDDTest+.txt"
    if nsl_train_path.exists() and nsl_test_path.exists():
        nsl_train = pd.read_csv(nsl_train_path, header=None, names=NSL_KDD_COLUMNS)
        nsl_test = pd.read_csv(nsl_test_path, header=None, names=NSL_KDD_COLUMNS)
        report.extend(
            audit_and_process(
                name="NSL-KDD",
                train_df=nsl_train,
                test_df=nsl_test,
                cat_cols=["protocol_type", "service", "flag"],
                target_col="label",
                leakage_cols=["difficulty"],
                binary_fn=lambda s: (s.astype(str).str.strip().str.lower() != "normal").astype(int),
                processed_dir=PROCESSED_DIR,
            )
        )
    else:
        print(f"[SKIP] NSL-KDD not found at {nsl_train_path} / {nsl_test_path}")

    # --- UNSW-NB15 ---
    unsw_train_path = RAW_DIR / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    unsw_test_path = RAW_DIR / "unsw_nb15" / "UNSW_NB15_testing-set.csv"
    if unsw_train_path.exists() and unsw_test_path.exists():
        unsw_train = pd.read_csv(unsw_train_path)
        unsw_test = pd.read_csv(unsw_test_path)
        report.extend(
            audit_and_process(
                name="UNSW-NB15",
                train_df=unsw_train,
                test_df=unsw_test,
                cat_cols=["proto", "service", "state"],
                target_col="label",
                leakage_cols=["id", "attack_cat"],
                binary_fn=lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype(int),
                processed_dir=PROCESSED_DIR,
            )
        )
    else:
        print(f"[SKIP] UNSW-NB15 not found at {unsw_train_path} / {unsw_test_path}")

    audit_path = DOCS_DIR / "week02_preprocessing_audit.md"
    audit_path.write_text("\n".join(report), encoding="utf-8")
    print(f"[OK] Saved audit report to {audit_path}")


if __name__ == "__main__":
    main()

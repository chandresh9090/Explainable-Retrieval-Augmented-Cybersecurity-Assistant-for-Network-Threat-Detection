from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures" / "week03"
DOC_PATH = ROOT / "docs" / "week03_eda_audit.md"

FIG_DIR.mkdir(parents=True, exist_ok=True)
DOC_PATH.parent.mkdir(parents=True, exist_ok=True)

# Clean white-background styling suitable for reports/slides
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})

# ---------------------------------------------------------------------------
# NSL-KDD schema & attack family mapping
# ---------------------------------------------------------------------------
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

NSL_FAMILY_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}


def find_file(filename: str) -> Path:
    matches = list(RAW_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {RAW_DIR}")
    return matches[0]


# ---------------------------------------------------------------------------
# Plotting & Audit Helpers
# ---------------------------------------------------------------------------
def plot_family_counts(
    train_s: pd.Series, test_s: pd.Series, title: str, out_path: Path
) -> pd.DataFrame:
    tr_cnt = train_s.value_counts()
    te_cnt = test_s.value_counts()
    df = pd.DataFrame({"train_count": tr_cnt, "test_count": te_cnt}).fillna(0).astype(int)
    df["train_pct"] = (df["train_count"] / len(train_s) * 100).round(3)
    df["test_pct"] = (df["test_count"] / len(test_s) * 100).round(3)
    df["pct_shift_pp"] = (df["test_pct"] - df["train_pct"]).round(3)
    df["rare_flag"] = np.where(
        (df["train_pct"] < 1.0) | (df["train_count"] < 100),
        "RARE (<1% or <100 train)",
        "Common",
    )
    df = df.sort_values("train_count", ascending=False)

    x = np.arange(len(df))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Log-scale raw counts
    axes[0].bar(x - w / 2, df["train_count"], w, label="Train", color="#2563EB")
    axes[0].bar(x + w / 2, df["test_count"], w, label="Test", color="#F97316")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df.index, rotation=30, ha="right")
    axes[0].set_ylabel("Count (log scale)")
    axes[0].set_title(f"{title} — Raw Counts")
    axes[0].legend()

    # Right: Normalized proportions (%)
    axes[1].bar(x - w / 2, df["train_pct"], w, label="Train %", color="#2563EB")
    axes[1].bar(x + w / 2, df["test_pct"], w, label="Test %", color="#F97316")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df.index, rotation=30, ha="right")
    axes[1].set_ylabel("Share of Split (%)")
    axes[1].set_title(f"{title} — Proportion Shift")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return df


def plot_traffic_distributions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    title: str,
    out_path: Path,
) -> pd.DataFrame:
    rows = []
    fig, axes = plt.subplots(1, len(features), figsize=(5.2 * len(features), 4.6))
    if len(features) == 1:
        axes = [axes]

    for ax, col in zip(axes, features):
        tr_raw = pd.to_numeric(train_df[col], errors="coerce").dropna().clip(lower=0)
        te_raw = pd.to_numeric(test_df[col], errors="coerce").dropna().clip(lower=0)

        tr_log = np.log1p(tr_raw)
        te_log = np.log1p(te_raw)

        ks_stat, ks_p = ks_2samp(tr_raw, te_raw)
        rows.append({
            "feature": col,
            "train_zero_pct": round((tr_raw == 0).mean() * 100, 2),
            "test_zero_pct": round((te_raw == 0).mean() * 100, 2),
            "train_median": round(float(tr_raw.median()), 4),
            "test_median": round(float(te_raw.median()), 4),
            "train_p95": round(float(tr_raw.quantile(0.95)), 4),
            "test_p95": round(float(te_raw.quantile(0.95)), 4),
            "train_max": round(float(tr_raw.max()), 4),
            "test_max": round(float(te_raw.max()), 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": f"{ks_p:.2e}",
        })

        bins = np.linspace(0, max(tr_log.max(), te_log.max(), 1.0), 45)
        ax.hist(tr_log, bins=bins, density=True, alpha=0.55, label="Train", color="#2563EB")
        ax.hist(te_log, bins=bins, density=True, alpha=0.50, label="Test", color="#F97316")
        ax.set_xlabel(f"log1p({col})")
        ax.set_ylabel("Density")
        ax.set_title(f"{col}\nKS={ks_stat:.3f}")
        ax.legend()

    fig.suptitle(f"{title} — Duration & Traffic-Volume Distributions", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def analyze_category_coverage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    title: str,
    out_path: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]]]:
    summary_rows = []
    details = {}

    fig, axes = plt.subplots(1, len(cat_cols), figsize=(5.0 * len(cat_cols), 4.2))
    if len(cat_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cat_cols):
        tr_vals = set(train_df[col].astype(str).str.strip().unique())
        te_vals = set(test_df[col].astype(str).str.strip().unique())

        shared = sorted(tr_vals & te_vals)
        train_only = sorted(tr_vals - te_vals)
        test_only = sorted(te_vals - tr_vals)

        details[col] = {
            "train_only": train_only,
            "test_only": test_only,
        }
        summary_rows.append({
            "column": col,
            "train_unique": len(tr_vals),
            "test_unique": len(te_vals),
            "shared": len(shared),
            "train_only": len(train_only),
            "test_only_unseen": len(test_only),
        })

        ax.bar(
            ["Shared", "Train only", "Test only"],
            [len(shared), len(train_only), len(test_only)],
            color=["#10B981", "#2563EB", "#EF4444"],
        )
        ax.set_title(f"{col} coverage")
        ax.set_ylabel("Unique categories")
        for idx, val in enumerate([len(shared), len(train_only), len(test_only)]):
            ax.text(idx, val + max(0.3, val * 0.03), str(val), ha="center", va="bottom", fontweight="bold")

    fig.suptitle(f"{title} — Train vs Test Category Coverage", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(summary_rows), details


def df_to_md(df: pd.DataFrame, include_index: bool = False) -> str:
    return df.to_markdown(index=include_index)


def format_list_preview(items: list[str], limit: int = 20) -> str:
    if not items:
        return "None"
    if len(items) <= limit:
        return ", ".join(f"`{x}`" for x in items)
    shown = ", ".join(f"`{x}`" for x in items[:limit])
    return f"{shown}, ... (+{len(items) - limit} more)"


def main() -> None:
    # 1. Load NSL-KDD
    nsl_train = pd.read_csv(find_file("KDDTrain+.txt"), header=None, names=NSL_COLUMNS)
    nsl_test = pd.read_csv(find_file("KDDTest+.txt"), header=None, names=NSL_COLUMNS)
    nsl_train["family"] = nsl_train["label"].str.strip().map(NSL_FAMILY_MAP).fillna("Other")
    nsl_test["family"] = nsl_test["label"].str.strip().map(NSL_FAMILY_MAP).fillna("Other")

    # 2. Load UNSW-NB15
    unsw_train = pd.read_csv(find_file("UNSW_NB15_training-set.csv"))
    unsw_test = pd.read_csv(find_file("UNSW_NB15_testing-set.csv"))
    unsw_train["attack_cat"] = unsw_train["attack_cat"].fillna("Normal").astype(str).str.strip()
    unsw_test["attack_cat"] = unsw_test["attack_cat"].fillna("Normal").astype(str).str.strip()

    # 3. Generate plots & stats
    nsl_fam = plot_family_counts(
        nsl_train["family"], nsl_test["family"], "NSL-KDD",
        FIG_DIR / "nsl_kdd_family_counts.png",
    )
    nsl_num = plot_traffic_distributions(
        nsl_train, nsl_test, ["duration", "src_bytes", "dst_bytes"], "NSL-KDD",
        FIG_DIR / "nsl_kdd_traffic_distributions.png",
    )
    nsl_cat_df, nsl_cat_det = analyze_category_coverage(
        nsl_train, nsl_test, ["protocol_type", "service", "flag"], "NSL-KDD",
        FIG_DIR / "nsl_kdd_category_coverage.png",
    )

    unsw_fam = plot_family_counts(
        unsw_train["attack_cat"], unsw_test["attack_cat"], "UNSW-NB15",
        FIG_DIR / "unsw_nb15_family_counts.png",
    )
    unsw_num = plot_traffic_distributions(
        unsw_train, unsw_test, ["dur", "sbytes", "dbytes"], "UNSW-NB15",
        FIG_DIR / "unsw_nb15_traffic_distributions.png",
    )
    unsw_cat_df, unsw_cat_det = analyze_category_coverage(
        unsw_train, unsw_test, ["proto", "service", "state"], "UNSW-NB15",
        FIG_DIR / "unsw_nb15_category_coverage.png",
    )

    # Verification assertions
    assert len(list(FIG_DIR.glob("*.png"))) == 6, "Expected 6 generated PNG figures."
    assert (nsl_fam["train_count"].sum() == len(nsl_train)) and (nsl_fam["test_count"].sum() == len(nsl_test))
    assert (unsw_fam["train_count"].sum() == len(unsw_train)) and (unsw_fam["test_count"].sum() == len(unsw_test))

    # Build Markdown audit report
    md = f"""# Week 03 — Exploratory Data Analysis & Distribution Shift Audit

Generated by `src/eda_week03.py` prior to model fitting.

---

## 1. NSL-KDD (`KDDTrain+` n={len(nsl_train):,}, `KDDTest+` n={len(nsl_test):,})

### Attack Family Imbalance
![NSL-KDD family counts](../reports/figures/week03/nsl_kdd_family_counts.png)

{df_to_md(nsl_fam, include_index=True)}

### Duration & Traffic-Volume Shift (`log1p` scale plotted)
![NSL-KDD traffic distributions](../reports/figures/week03/nsl_kdd_traffic_distributions.png)

{df_to_md(nsl_num)}

### Train/Test Category Coverage
![NSL-KDD category coverage](../reports/figures/week03/nsl_kdd_category_coverage.png)

{df_to_md(nsl_cat_df)}

- `protocol_type` unseen in test: {format_list_preview(nsl_cat_det["protocol_type"]["test_only"])}
- `service` unseen in test: {format_list_preview(nsl_cat_det["service"]["test_only"])}
- `flag` unseen in test: {format_list_preview(nsl_cat_det["flag"]["test_only"])}
- `service` train-only: {format_list_preview(nsl_cat_det["service"]["train_only"])}

---

## 2. UNSW-NB15 (Train n={len(unsw_train):,}, Test n={len(unsw_test):,})

### Attack Family Imbalance
![UNSW-NB15 family counts](../reports/figures/week03/unsw_nb15_family_counts.png)

{df_to_md(unsw_fam, include_index=True)}

### Duration & Traffic-Volume Shift (`log1p` scale plotted)
![UNSW-NB15 traffic distributions](../reports/figures/week03/unsw_nb15_traffic_distributions.png)

{df_to_md(unsw_num)}

### Train/Test Category Coverage
![UNSW-NB15 category coverage](../reports/figures/week03/unsw_nb15_category_coverage.png)

{df_to_md(unsw_cat_df)}

- `proto` unseen in test: {format_list_preview(unsw_cat_det["proto"]["test_only"])}
- `service` unseen in test: {format_list_preview(unsw_cat_det["service"]["test_only"])}
- `state` unseen in test: {format_list_preview(unsw_cat_det["state"]["test_only"])}
- `proto` train-only: {format_list_preview(unsw_cat_det["proto"]["train_only"])}
- `state` train-only: {format_list_preview(unsw_cat_det["state"]["train_only"])}

---

## 3. Modeling Implications Recorded Before Fitting
- **Severe class imbalance:** Use macro-F1, per-class recall, and PR-AUC alongside accuracy; evaluate `class_weight="balanced"` or controlled oversampling on training folds only.
- **Unseen test categories:** Confirms why Week 02's `OneHotEncoder(handle_unknown="ignore")` is mandatory to avoid inference crashes.
- **Train/test covariate & label shift:** Inspect KS statistics and `pct_shift_pp` above when diagnosing test-set precision/recall drops compared to cross-validation scores.
"""
    DOC_PATH.write_text(md, encoding="utf-8")
    print(f"Saved 6 plots to {FIG_DIR}")
    print(f"Saved audit report to {DOC_PATH}")


if __name__ == "__main__":
    main()
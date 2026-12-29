from pathlib import Path
import pandas as pd

# Official 41 NSL-KDD features + label + difficulty_level
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "attack_label", "difficulty_level"
]

# Complete canonical mapping for all NSL-KDD train & test attack subtypes
NSL_ATTACK_FAMILY_MAP = {
    "normal": "Benign",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L (Remote to Local)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L", "worm": "R2L",
    # U2R (User to Root)
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def inspect_nsl_kdd(data_dir: Path) -> str:
    train_path = data_dir / "KDDTrain+.txt"
    test_path = data_dir / "KDDTest+.txt"
    test21_path = data_dir / "KDDTest-21.txt"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Missing KDDTrain+.txt or KDDTest+.txt in data/raw/nsl_kdd/")

    train_df = pd.read_csv(train_path, names=NSL_KDD_COLUMNS)
    test_df = pd.read_csv(test_path, names=NSL_KDD_COLUMNS)

    for df in (train_df, test_df):
        df["attack_label"] = df["attack_label"].str.strip().str.lower()
        df["attack_family"] = df["attack_label"].map(NSL_ATTACK_FAMILY_MAP)
        df["binary_label"] = (df["attack_family"] != "Benign").astype(int)

    # Verification checks
    unmapped_train = train_df[train_df["attack_family"].isna()]["attack_label"].unique().tolist()
    unmapped_test = test_df[test_df["attack_family"].isna()]["attack_label"].unique().tolist()
    test_only_attacks = sorted(set(test_df["attack_label"]) - set(train_df["attack_label"]))

    categorical_cols = ["protocol_type", "service", "flag"]
    numerical_cols = [c for c in NSL_KDD_COLUMNS[:-2] if c not in categorical_cols]
    zero_var_cols = [c for c in numerical_cols if train_df[c].nunique() <= 1]

    lines = [
        "# Week 01 Dataset Verification Audit",
        "",
        "## 1. Primary Benchmark: NSL-KDD",
        "",
        "### Partition Summary",
        "| Partition | Rows | Columns | Missing Values | Exact Duplicates |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| `KDDTrain+` | {len(train_df):,} | {train_df.shape[1] - 2} | {train_df.isna().sum().sum()} | {train_df.duplicated().sum()} |",
        f"| `KDDTest+` | {len(test_df):,} | {test_df.shape[1] - 2} | {test_df.isna().sum().sum()} | {test_df.duplicated().sum()} |",
    ]

    if test21_path.exists():
        test21_df = pd.read_csv(test21_path, names=NSL_KDD_COLUMNS)
        lines.append(
            f"| `KDDTest-21` | {len(test21_df):,} | {test21_df.shape[1]} | {test21_df.isna().sum().sum()} | {test21_df.duplicated().sum()} |"
        )

    lines.extend([
        "",
        "### Attack Family Distribution",
        "| Attack Family | Train Count | Train % | Test Count | Test % |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])

    for family in ["Benign", "DoS", "Probe", "R2L", "U2R"]:
        tr_c = int((train_df["attack_family"] == family).sum())
        te_c = int((test_df["attack_family"] == family).sum())
        lines.append(
            f"| **{family}** | {tr_c:,} | {tr_c / len(train_df) * 100:.2f}% | {te_c:,} | {te_c / len(test_df) * 100:.2f}% |"
        )

    lines.extend([
        "",
        "### Label & Feature Verification",
        f"- **Unmapped Train Labels:** `{unmapped_train}` (Must be empty)",
        f"- **Unmapped Test Labels:** `{unmapped_test}` (Must be empty)",
        f"- **Zero-Day / Test-Only Attack Subtypes ({len(test_only_attacks)}):** `{', '.join(test_only_attacks)}`",
        f"- **Categorical Features ({len(categorical_cols)}):** `{', '.join(categorical_cols)}`",
        f"- **Numerical Features ({len(numerical_cols)}):** 38 features available",
        f"- **Constant / Zero-Variance Features in Train:** `{zero_var_cols}` (Note: `num_outbound_cmds` is all zeros and safe to drop in Week 02)",
    ])

    return "\n".join(lines)


def inspect_unsw_nb15(data_dir: Path) -> str:
    path_a = data_dir / "UNSW_NB15_training-set.csv"
    path_b = data_dir / "UNSW_NB15_testing-set.csv"

    if not path_a.exists() or not path_b.exists():
        return "\n\n## 2. Transfer Benchmark: UNSW-NB15\n\n*Status: Not yet downloaded to `data/raw/unsw_nb15/`.*"

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    # Handle swapped Kaggle filenames (testing-set has 175,341 train rows; training-set has 82,332 test rows)
    if len(df_b) > len(df_a):
        tr, te = df_b, df_a
        tr_file, te_file = path_b.name, path_a.name
        swap_note = "Detected swapped Kaggle filenames; assigned by official split size (175,341 train / 82,332 test)."
    else:
        tr, te = df_a, df_b
        tr_file, te_file = path_a.name, path_b.name
        swap_note = "Standard filename alignment (no swap detected)."

    tr["attack_cat"] = tr["attack_cat"].fillna("MISSING").astype(str).str.strip()
    te["attack_cat"] = te["attack_cat"].fillna("MISSING").astype(str).str.strip()

    tr_dups = int(tr.drop(columns=["id"], errors="ignore").duplicated().sum())
    te_dups = int(te.drop(columns=["id"], errors="ignore").duplicated().sum())

    lines = [
        "",
        "## 2. Transfer Benchmark: UNSW-NB15 (Kept Separate)",
        "",
        f"> **Partition Note:** {swap_note}",
        "",
        "| Role | Source File | Rows | Columns | Missing Values | Duplicates (excl. `id`) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
        f"| Train | `{tr_file}` | {len(tr):,} | {tr.shape[1]} | {int(tr.isna().sum().sum())} | {tr_dups:,} |",
        f"| Test | `{te_file}` | {len(te):,} | {te.shape[1]} | {int(te.isna().sum().sum())} | {te_dups:,} |",
        "",
        "### Attack Categories (`attack_cat`)",
        "| Category | Train Count | Test Count |",
        "| :--- | ---: | ---: |",
    ]

    all_cats = sorted(set(tr["attack_cat"].unique()) | set(te["attack_cat"].unique()))
    for cat in all_cats:
        tr_c = int((tr["attack_cat"] == cat).sum())
        te_c = int((te["attack_cat"] == cat).sum())
        lines.append(f"| {cat} | {tr_c:,} | {te_c:,} |")

    return "\n".join(lines)



if __name__ == "__main__":
    nsl_report = inspect_nsl_kdd(Path("data/raw/nsl_kdd"))
    unsw_report = inspect_unsw_nb15(Path("data/raw/unsw_nb15"))

    output_path = Path("docs/week01_data_audit.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(nsl_report + unsw_report + "\n", encoding="utf-8")
    print(f"Verification complete. Audit saved to {output_path}")
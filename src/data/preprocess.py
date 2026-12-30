from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]


def build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
    )


def audit_and_process(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    target_col: str,
    leakage_cols: list[str],
    binary_fn,
    processed_dir: Path,
) -> list[str]:
    notes = [f"## {name}", ""]

    # 1. Remove leakage-prone attributes & separate target
    drop_train = [c for c in leakage_cols if c in train_df.columns]
    drop_test = [c for c in leakage_cols if c in test_df.columns]
    dropped = sorted(set(drop_train) | set(drop_test))
    notes.append(f"- **Dropped leakage-prone / identifier columns:** `{dropped}`")

    y_train = binary_fn(train_df[target_col])
    y_test = binary_fn(test_df[target_col])

    X_train_raw = train_df.drop(columns=[target_col] + drop_train, errors="ignore").copy()
    X_test_raw = test_df.drop(columns=[target_col] + drop_test, errors="ignore").copy()

    common_cols = [c for c in X_train_raw.columns if c in X_test_raw.columns]
    X_train_raw = X_train_raw[common_cols]
    X_test_raw = X_test_raw[common_cols]

    # 2. Identify categorical vs numeric fields
    present_cat = [c for c in cat_cols if c in X_train_raw.columns]
    present_num = [c for c in X_train_raw.columns if c not in present_cat]
    notes.append(f"- **Categorical fields encoded (`handle_unknown='ignore'`):** `{present_cat}`")
    notes.append(f"- **Continuous/numeric fields scaled (train stats only):** `{len(present_num)}` columns")

    # Normalize categorical strings & check unseen categories in test
    unseen_summary = {}
    for col in present_cat:
        X_train_raw[col] = X_train_raw[col].astype(str).str.strip().str.lower()
        X_test_raw[col] = X_test_raw[col].astype(str).str.strip().str.lower()
        unseen = sorted(set(X_test_raw[col].unique()) - set(X_train_raw[col].unique()))
        if unseen:
            unseen_summary[col] = unseen

    notes.append(
        f"- **Unseen categories in test set (safely ignored as all-zeros):** "
        f"`{unseen_summary if unseen_summary else 'None'}`"
    )

    # 3. Ensure numeric columns are strictly numeric
    for col in present_num:
        X_train_raw[col] = pd.to_numeric(X_train_raw[col], errors="coerce")
        X_test_raw[col] = pd.to_numeric(X_test_raw[col], errors="coerce")

    # 4. Fit ONLY on train, transform both train and test
    preprocessor = build_preprocessor(present_cat, present_num)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    # 5. Verification assertions
    assert not np.isnan(X_train).any() and not np.isnan(X_test).any(), f"{name}: NaN detected!"
    assert not np.isinf(X_train).any() and not np.isinf(X_test).any(), f"{name}: Inf detected!"
    assert X_train.shape[1] == X_test.shape[1], f"{name}: Train/Test feature count mismatch!"

    n_cat_features = X_train.shape[1] - len(present_num)
    num_train_scaled = X_train[:, n_cat_features:]
    max_abs_mean = float(np.max(np.abs(num_train_scaled.mean(axis=0))))
    stds = num_train_scaled.std(axis=0)
    non_const_stds = stds[stds > 1e-8]
    max_std_dev = float(np.max(np.abs(non_const_stds - 1.0))) if len(non_const_stds) else 0.0

    notes.append(f"- **Train shape:** `{X_train.shape}` | **Test shape:** `{X_test.shape}`")
    notes.append(f"- **Max |mean| on scaled train numeric features:** `{max_abs_mean:.6f}`")
    notes.append(f"- **Max |std - 1| on non-constant train numeric features:** `{max_std_dev:.6f}`")
    notes.append(f"- **Target balance (train attack rate):** `{float(y_train.mean()):.4f}`")
    notes.append(f"- **Target balance (test attack rate):** `{float(y_test.mean()):.4f}`")
    notes.append("")

    # 6. Save outputs to git-ignored data/processed/
    processed_dir.mkdir(parents=True, exist_ok=True)
    slug = name.lower().replace("-", "_").replace(" ", "_")
    joblib.dump(preprocessor, processed_dir / f"{slug}_preprocessor.joblib")
    np.savez_compressed(
        processed_dir / f"{slug}_week02.npz",
        X_train=X_train.astype(np.float32),
        y_train=y_train.to_numpy(dtype=np.int8),
        X_test=X_test.astype(np.float32),
        y_test=y_test.to_numpy(dtype=np.int8),
    )

    print(f"[OK] {name}: train={X_train.shape}, test={X_test.shape} -> {processed_dir / f'{slug}_week02.npz'}")
    return notes
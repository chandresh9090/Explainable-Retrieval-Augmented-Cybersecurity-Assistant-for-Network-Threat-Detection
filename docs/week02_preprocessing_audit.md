# Week 02 — Preprocessing & Leakage Audit

Encoders (`OneHotEncoder(handle_unknown='ignore')`) and scalers (`StandardScaler`) are fit strictly on training splits.

## NSL-KDD

- **Dropped leakage-prone / identifier columns:** `['difficulty']`
- **Categorical fields encoded (`handle_unknown='ignore'`):** `['protocol_type', 'service', 'flag']`
- **Continuous/numeric fields scaled (train stats only):** `38` columns
- **Unseen categories in test set (safely ignored as all-zeros):** `None`
- **Train shape:** `(125973, 122)` | **Test shape:** `(22544, 122)`
- **Max |mean| on scaled train numeric features:** `0.000000`
- **Max |std - 1| on non-constant train numeric features:** `0.000000`
- **Target balance (train attack rate):** `0.4654`
- **Target balance (test attack rate):** `0.5692`

## UNSW-NB15

- **Dropped leakage-prone / identifier columns:** `['attack_cat', 'id']`
- **Categorical fields encoded (`handle_unknown='ignore'`):** `['proto', 'service', 'state']`
- **Continuous/numeric fields scaled (train stats only):** `39` columns
- **Unseen categories in test set (safely ignored as all-zeros):** `{'proto': ['icmp', 'rtp'], 'state': ['eco', 'no', 'par', 'urn']}`
- **Train shape:** `(82332, 190)` | **Test shape:** `(175341, 190)`
- **Max |mean| on scaled train numeric features:** `0.000000`
- **Max |std - 1| on non-constant train numeric features:** `0.000000`
- **Target balance (train attack rate):** `0.5506`
- **Target balance (test attack rate):** `0.6806`

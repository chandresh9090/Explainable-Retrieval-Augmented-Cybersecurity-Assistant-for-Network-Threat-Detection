# Dataset & Split Protocol

## 1. Primary Benchmark: NSL-KDD
- **Source:** Tavallaee et al., CISDA 2009 (ISCX NSL-KDD)
- **Official Partitions:**
  - `KDDTrain+` (125,973 rows) → Used **exclusively** for model training and stratified 5-fold cross-validation / validation split (80/20 stratified on `attack_family`).
  - `KDDTest+` (22,544 rows) → Locked **final holdout test set**. Never fit scalers, encoders, or SMOTE on this partition.
  - `KDDTest-21` (11,850 rows) → Secondary stress-test set excluding trivial records (difficulty = 21).
- **Zero-Day Reality Check:** `KDDTest+` contains attack subtypes absent from `KDDTrain+` (e.g., `mscan`, `saint`, `apache2`, `mailbomb`, `snmpgetattack`). Models must generalize to unseen variants rather than memorizing subtype distributions.
- **Target Definitions:**
  - **Binary:** `0` = Benign (`normal`), `1` = Malicious (all attack families).
  - **Multi-class (5-class):** `Benign`, `DoS`, `Probe`, `R2L`, `U2R`.
- **Feature Notes:** 41 raw features (3 categorical: `protocol_type`, `service`, `flag`; 38 numerical). `difficulty_level` is metadata and **must be dropped** before model training to prevent target leakage.

## 2. Secondary Benchmark: UNSW-NB15 (Transfer & Comparative Analysis)
- **Source:** Moustafa & Slay, MilCIS 2015 (UNSW Canberra Cyber Range Lab)
- **Isolation Rule:** Stored in `data/raw/unsw_nb15/` and never concatenated with NSL-KDD.
- **Official Partitions:** `UNSW_NB15_training-set.csv` (175,341 rows) and `UNSW_NB15_testing-set.csv` (82,332 rows).
- **Role:** Used to evaluate pipeline transferability and modern attack generalization (`Fuzzers`, `Exploits`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`, `Backdoors`, `Analysis`, `DoS`).
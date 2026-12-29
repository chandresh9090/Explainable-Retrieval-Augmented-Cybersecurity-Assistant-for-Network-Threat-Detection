# Week 01 Dataset Verification Audit

## 1. Primary Benchmark: NSL-KDD

### Partition Summary
| Partition | Rows | Columns | Missing Values | Exact Duplicates |
| :--- | ---: | ---: | ---: | ---: |
| `KDDTrain+` | 125,973 | 43 | 0 | 0 |
| `KDDTest+` | 22,544 | 43 | 0 | 0 |
| `KDDTest-21` | 11,850 | 43 | 0 | 0 |

### Attack Family Distribution
| Attack Family | Train Count | Train % | Test Count | Test % |
| :--- | ---: | ---: | ---: | ---: |
| **Benign** | 67,343 | 53.46% | 9,711 | 43.08% |
| **DoS** | 45,927 | 36.46% | 7,458 | 33.08% |
| **Probe** | 11,656 | 9.25% | 2,421 | 10.74% |
| **R2L** | 995 | 0.79% | 2,887 | 12.81% |
| **U2R** | 52 | 0.04% | 67 | 0.30% |

### Label & Feature Verification
- **Unmapped Train Labels:** `[]` (Must be empty)
- **Unmapped Test Labels:** `[]` (Must be empty)
- **Zero-Day / Test-Only Attack Subtypes (17):** `apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint, sendmail, snmpgetattack, snmpguess, sqlattack, udpstorm, worm, xlock, xsnoop, xterm`
- **Categorical Features (3):** `protocol_type, service, flag`
- **Numerical Features (38):** 38 features available
- **Constant / Zero-Variance Features in Train:** `['num_outbound_cmds']` (Note: `num_outbound_cmds` is all zeros and safe to drop in Week 02)
## 2. Transfer Benchmark: UNSW-NB15 (Kept Separate)

> **Partition Note:** Detected swapped Kaggle filenames; assigned by official split size (175,341 train / 82,332 test).

| Role | Source File | Rows | Columns | Missing Values | Duplicates (excl. `id`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Train | `UNSW_NB15_testing-set.csv` | 175,341 | 45 | 0 | 67,601 |
| Test | `UNSW_NB15_training-set.csv` | 82,332 | 45 | 0 | 26,387 |

### Attack Categories (`attack_cat`)
| Category | Train Count | Test Count |
| :--- | ---: | ---: |
| Analysis | 2,000 | 677 |
| Backdoor | 1,746 | 583 |
| DoS | 12,264 | 4,089 |
| Exploits | 33,393 | 11,132 |
| Fuzzers | 18,184 | 6,062 |
| Generic | 40,000 | 18,871 |
| Normal | 56,000 | 37,000 |
| Reconnaissance | 10,491 | 3,496 |
| Shellcode | 1,133 | 378 |
| Worms | 130 | 44 |

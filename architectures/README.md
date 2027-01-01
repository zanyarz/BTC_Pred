# Architecture Research - Unified Transformer Generations

## Phase 1

Phase 1 investigates successive Unified Attention architecture designs, targeting lower validation mean absolute error (MAE) and fewer trainable parameters. The architecture search is frozen at V87 for this phase.

### Comprehensive Ranking Table

Ranked by validation price MAE (USD), ascending. Parameter counts are reported for the Phase 1 configuration: 2 blocks, 8 heads, key dimension 16, FF dimension 128, lookback 1, 5-minute forecast horizon, MAE loss, seed 42, and a training budget of 100 epochs. Persistence validation MAE: **53.3689 USD** (reference baseline, not a ranked neural architecture).

**Depth Sensitive:** ✓ = observed numerical training failure in the earlier four-block, reduced-width experiment with ReLU residual activation; — = no such failure established in the available evidence (including untested architectures). A dash does not certify depth independence. Width and depth changed together in that experiment, so depth alone has not been isolated as the cause. GEPS (V64–V87) is a stability-oriented design series, not yet a verified depth-insensitive family.

| Rank | Architecture Version | Parameters | Validation MAE (USD) | Depth Sensitive |
| ---: | :--- | ---: | ---: | :---: |
| 1 | V76 | 19,457 | 53.9930 | — |
| 2 | V86 | 19,457 | 54.0046 | — |
| 3 | V87 | 19,457 | 54.0078 | — |
| 4 | V85 | 19,457 | 54.0116 | — |
| 5 | V44 | 19,457 | 54.0274 | ✓ |
| 6 | V80 | 19,457 | 54.0510 | — |
| 7 | V40 | 19,457 | 54.0585 | — |
| 8 | V81 | 19,457 | 54.1703 | — |
| 9 | V83 | 19,457 | 54.1708 | — |
| 10 | V51 | 19,457 | 54.2121 | ✓ |
| 11 | V78 | 19,457 | 54.2218 | — |
| 12 | V52 | 19,457 | 54.2237 | — |
| 13 | V82 | 19,457 | 54.2298 | — |
| 14 | V77 | 19,457 | 54.2812 | — |
| 15 | V53 | 19,457 | 54.2861 | ✓ |
| 16 | V79 | 19,457 | 54.3151 | — |
| 17 | V84 | 19,457 | 54.3188 | — |
| 18 | V45 | 19,457 | 54.3191 | — |
| 19 | V42 | 19,457 | 54.3453 | ✓ |
| 20 | V75 | 19,457 | 54.3880 | — |
| 21 | V46 | 19,457 | 54.4751 | — |
| 22 | V49 | 19,457 | 54.5405 | — |
| 23 | V50 | 19,457 | 54.5418 | — |
| 24 | V54 | 19,457 | 54.5432 | — |
| 25 | V56 | 19,457 | 54.5485 | — |
| 26 | V37 | 19,457 | 54.5605 | — |
| 27 | V43 | 19,457 | 54.5749 | — |
| 28 | V47 | 19,457 | 54.5860 | — |
| 29 | V34 | 19,457 | 54.6279 | — |
| 30 | V41 | 19,457 | 54.6667 | — |
| 31 | V48 | 19,457 | 54.7460 | — |
| 32 | V73 | 19,969 | 54.7984 | — |
| 33 | V55 | 19,457 | 54.7995 | — |
| 34 | V70 | 19,969 | 54.9019 | — |
| 35 | V38 | 35,969 | 54.9327 | — |
| 36 | V35 | 35,969 | 55.0853 | — |
| 37 | V39 | 35,969 | 55.0994 | — |
| 38 | V24 | 52,481 | 55.1602 | — |
| 39 | V14 | 52,481 | 55.2013 | — |
| 40 | V25 | 52,481 | 55.2040 | — |
| 41 | V65 | 19,969 | 55.2440 | — |
| 42 | V74 | 19,969 | 55.2777 | — |
| 43 | V67 | 19,969 | 55.2999 | — |
| 44 | V18 | 52,481 | 55.3040 | — |
| 45 | V60 | 20,225 | 55.3360 | — |
| 46 | V31 | 35,969 | 55.3449 | — |
| 47 | V57 | 19,457 | 55.4517 | — |
| 48 | V29 | 35,969 | 55.4825 | — |
| 49 | V12 | 52,481 | 55.5052 | — |
| 50 | V32 | 35,969 | 55.6087 | — |
| 51 | V27 | 35,969 | 55.7167 | — |
| 52 | V66 | 19,969 | 55.7240 | — |
| 53 | V64 | 19,969 | 55.8598 | — |
| 54 | V33 | 35,969 | 55.9264 | — |
| 55 | V23 | 52,481 | 55.9295 | — |
| 56 | V58 | 20,225 | 55.9328 | — |
| 57 | V26 | 52,481 | 55.9521 | — |
| 58 | V36 | 35,969 | 56.0353 | — |
| 59 | V59 | 20,225 | 56.0707 | — |
| 60 | V63 | 19,969 | 56.3585 | — |
| 61 | V61 | 19,969 | 56.4703 | — |
| 62 | V7 | 35,969 | 56.6399 | — |
| 63 | V8 | 35,969 | 56.6399 | — |
| 64 | V20 | 52,481 | 56.6965 | — |
| 65 | V3 | 377,601 | 56.8530 | — |
| 66 | V15 | 52,481 | 56.9153 | — |
| 67 | V62 | 19,969 | 56.9801 | — |
| 68 | V17 | 52,481 | 57.0518 | — |
| 69 | V19 | 52,481 | 57.1702 | — |
| 70 | V68 | 19,969 | 57.1928 | — |
| 71 | V16 | 52,481 | 57.2078 | — |
| 72 | V71 | 19,969 | 57.3155 | — |
| 73 | V1 | 377,601 | 57.5106 | — |
| 74 | V22 | 52,481 | 57.6393 | — |
| 75 | V69 | 19,969 | 57.6951 | — |
| 76 | V72 | 19,969 | 57.7281 | — |
| 77 | V2 | 377,601 | 57.7910 | — |
| 78 | V28 | 19,457 | 58.0105 | — |
| 79 | V6 | 377,601 | 58.3685 | — |
| 80 | V4 | 377,601 | 58.5639 | — |
| 81 | V10 | 35,969 | 58.6444 | — |
| 82 | V9 | 35,969 | 58.9652 | — |
| 83 | V5 | 377,601 | 59.1205 | — |
| 84 | V11 | 52,481 | 72.1946 | — |
| 85 | V30 | 19,457 | 84.3829 | — |
| 86 | V13 | 52,481 | 469.8402 | — |
| 87 | V21 | 52,481 | 549.9092 | — |

### Phase 1 findings

- V76 is the validation MAE leader (53.9930 USD; 19,457 parameters).
- V87 is the strongest fully bounded fusion candidate in the completed Tanh/GELU factorial study (54.0078 USD; 19,457 parameters).
- Relative to the historical V1 baseline, V76 reduces trainable parameters by 94.85% and validation MAE by approximately 6.12%.
- All eight Tanh/GELU combinations were evaluated with outer ReLU fixed. The four combinations using Tanh on the combined stream outperform the four using GELU on that stream.
- GEPS denotes the Gradient Explosion Patch Series (V64–V87). Bounded fusion is a design property, not proof of stable gradients throughout the model.
- Persistence remains unbeaten. Rankings are validation-based, not independent test results; multi-seed and depth-controlled validation remain necessary.

**Data provenance:** V2–V63 and V64–V87 are taken from the archived Phase 1 training summaries dated 2026-12-27 (060512 and 202942 archive snapshots, respectively). V1 is the historical Phase 1 record (57.51058 USD, 377,601 parameters), not independently recovered from those archives. Superseded architecture revisions and compact four-block experiments are excluded from this ranking.

## Phase 2

### Selected Architectures

The top 34 Phase 1 architectures (all below 20,000 parameters) are shortlisted, excluding the four marked depth sensitive (V42, V44, V51 and V53). The remaining 30 candidates retain their original Phase 1 ranks and metrics. Selection does not establish depth independence.

| Phase 1 Rank | Architecture Version | Phase 1 Parameters | Phase 1 Validation MAE (USD) | Depth Sensitive |
| ---: | :--- | ---: | ---: | :---: |
| 1 | V76 | 19,457 | 53.9930 | — |
| 2 | V86 | 19,457 | 54.0046 | — |
| 3 | V87 | 19,457 | 54.0078 | — |
| 4 | V85 | 19,457 | 54.0116 | — |
| 6 | V80 | 19,457 | 54.0510 | — |
| 7 | V40 | 19,457 | 54.0585 | — |
| 8 | V81 | 19,457 | 54.1703 | — |
| 9 | V83 | 19,457 | 54.1708 | — |
| 11 | V78 | 19,457 | 54.2218 | — |
| 12 | V52 | 19,457 | 54.2237 | — |
| 13 | V82 | 19,457 | 54.2298 | — |
| 14 | V77 | 19,457 | 54.2812 | — |
| 16 | V79 | 19,457 | 54.3151 | — |
| 17 | V84 | 19,457 | 54.3188 | — |
| 18 | V45 | 19,457 | 54.3191 | — |
| 20 | V75 | 19,457 | 54.3880 | — |
| 21 | V46 | 19,457 | 54.4751 | — |
| 22 | V49 | 19,457 | 54.5405 | — |
| 23 | V50 | 19,457 | 54.5418 | — |
| 24 | V54 | 19,457 | 54.5432 | — |
| 25 | V56 | 19,457 | 54.5485 | — |
| 26 | V37 | 19,457 | 54.5605 | — |
| 27 | V43 | 19,457 | 54.5749 | — |
| 28 | V47 | 19,457 | 54.5860 | — |
| 29 | V34 | 19,457 | 54.6279 | — |
| 30 | V41 | 19,457 | 54.6667 | — |
| 31 | V48 | 19,457 | 54.7460 | — |
| 32 | V73 | 19,969 | 54.7984 | — |
| 33 | V55 | 19,457 | 54.7995 | — |
| 34 | V70 | 19,969 | 54.9019 | — |

### Phase 2 findings

Phase 2 investigated configuration optimization using V76, the Phase 1 validation MAE leader. The experiments varied attention head count, key dimension, feed-forward width, block count and training budget.

The selected configuration is `main_phase2_exp15`:

| Parameter | Value |
| --- | --- |
| Architecture | V76 |
| Blocks | 2 |
| Attention heads | 4 |
| Key dimension | 32 |
| Feed-forward dimension | 128 |
| Lookback | 1 |
| Forecast horizon | 5 minutes |
| Loss | MAE |
| Learning-rate scheduler | Cosine |
| Batch size | 128 |
| Training budget | 100 epochs |
| Validation price MAE (USD) | 53.8488 |

The selected configuration improved upon the Phase 1 V76 validation MAE of 53.9930 USD, but did not outperform the persistence reference of 53.3689 USD. Increasing architectural depth or width did not consistently improve validation MAE in the tested configurations. These findings are validation-based and do not establish independent test-set superiority.

## Phase 3

Although the Combined Volume–Price Squared Loss (CVPSL) represents an interesting research objective for joint price and volume learning, it did not improve validation MAE for price prediction in the conducted experiments. Whether CVPSL provides superior forecasting performance during live inference remains an open research question.

> Canonical recovery, 2026-10-25, input HEAD `cf885b0`: [PROJECT_STATE](../PROJECT_STATE.md), [decisions/invariants](../DECISIONS.md), [experiments](../EXPERIMENTS.md), [tasks](../TASKS.md), [audit/evidence](PROJECT_STATE_AUDIT_20261025.md). This file remains the detailed historical checkpoint log; its older `next step`, `running`, and completion claims must be read with their dated scope. Full discovery currently has 665 PASS, 2 FAIL and 8 ERROR (675 total). The October 22 statement that the protected scorer is unimplemented/gated false was superseded by October 23 code, approval and completed retrospective scoring (E0030). The old 180-day A/B/C/D recommendation was superseded by D0010. The separate dynamic-history gate and zero-window shadow pilot remain blocked. No training, refit, protected-row scoring, collector launch or order was performed by this recovery.

<!-- BTC_CANDIDATE_SHADOW_20261023_BEGIN -->
## Frozen BTC A/B/C/D read-only shadow collector and L2 sources — 2026-10-23

- Status: shadow implementation and ten focused `unittest` checks are complete; live three-window pilot is blocked before model initialization. Binance `/fapi/v1/time` returned 200; DNS resolution for `gamma-api.polymarket.com` and `clob.polymarket.com` failed with Windows `getaddrinfo` error 11002. Zero live windows, Gamma settlements, or background process; exact preflight is preserved in the local collector SQLite database.
- Historical coverage: local PMXT v2 archive ends 2026-08-10 00:00 UTC, before TWAP60 starts. Its zero ledger rows are absent raw history, not selector/index/quality exclusion. Vike's free real sample reconstructed both token books at T−60 and T−59 from full snapshots and ordered deltas; per-token T−59 $5 ask walks were $5.17150 and $5.175 cash debit under the date-assigned 0.07 fee estimate. Token orientation and Gamma outcome were not inferred. Target historical Vike retrieval is about 101.9 GB and needs a free API key; PMData is another account/key route. No account was created, archive purchased, historical TWAP60 economics replayed, or old economic result extended to TWAP60.
- The no-order runner uses existing BASE70, taker-flow and causal memory/ESN feature engines and frozen A/B/C/D bundles. It records Gamma identity, source inputs/provenance, full books for both outcome tokens at T−60/T−59, member and ensemble predictions, actual readiness, hypothetical $5 execution cost and later Gamma resolution. REST gap repair restores state but never backfills predictions. Checkpoint identity/checksum, duplicate/gap, late signal, UP/DOWN mapping, ask-depth/fee, and static no-order API checks pass.
- Full model-path latency has not been measured because preflight prevented cold start. The runner records cold initialization, checkpoint restore/replay, REST warm-up, normal candle, BASE70 incremental/snapshot, memory/ESN, taker-flow, inference and receipt-to-ready timings once reachable. Database path: `data/analysis/polymarket/BTC/btc_candidate_shadow_20261023/shadow.sqlite3`; flush per candle/market, checkpoint hourly and per market, WAL truncation on checkpoint, no automatic deletion/rotation, 50 GB hard stop, planning growth 0.01–0.06 GB/day (not yet measured).
- Replaces the earlier arbitrary 180-day recommendation: selected precision plan is a 2% of $5 MDE, 80% power, two-sided family-wise alpha 0.05 across A-vs-cash and D-vs-B, and one final look. Planning upper-sigma independent counts are 22,701 A trades and 4,501 D/B-union trades; under the registered six trades/day, three-day `rho=0.05` scenario these are 41,997 / 8,327 trades; the A count implies 7,000 days while 2,334 complete nonoverlapping three-day blocks require 7,002 days. These are unrepresentative single-price planning estimates, not a TWAP60 wait requirement; other project work is not blocked on accumulation.
- Report: [shadow L2 source review, sample replay and pilot result](../reports/btc_preopen/btc_candidate_shadow_sources_and_pilot_20261023.md). Protocol: [frozen shadow configuration](../configs/research/btc_candidate_shadow_20261023.json). Run/resume: `python run_btc_candidate_shadow_20261023.py`; stop with Ctrl+C in the foreground.
<!-- BTC_CANDIDATE_SHADOW_20261023_END -->

<!-- BTC_DISCREPANCY_REGIMES_20261023_BEGIN -->
## Binance–Polymarket disagreement by historical settlement rule - 2026-10-23

- Status: complete on the existing 79,650 resolved-label common sample; no model changes, training, economic rescoring, Chainlink request, or paid access.
- Seven individual Polymarket rules pages (including the directly adjacent markets around both boundaries) confirm single-price → TWAP30 at 2026-08-07 00:00 UTC and TWAP30 → TWAP60 at 2026-08-14 00:00 UTC. All seven page rules match the supplied calendar; no conflict observed. The accessible changelog text capture omits the cited changes. Per-market rule text is absent for the other 79,643 rows, which are date-assigned for analysis and remain unconfirmed individually.
- Calendar-assigned disagreement rates: single price 2,256/62,084 (3.63%), TWAP30 175/2,016 (8.68%), TWAP60 1,762/15,550 (11.33%). Single-price confirmation is 1,980/51,430 (3.85%) and single-price holdout is 276/10,654 (2.59%); the observed increase is in post-transition holdout, without causal attribution. All seven frozen Binance move bins have shared support across the three assigned regimes.
- Correction: the prior report's 60s-for-all-sample contract description was too broad; saved Gamma labels and disagreement rates remain unchanged. The previous report also had incorrect aggregate direction cells: corrected confirmation directions are 986/994, and holdout directions 1,090/1,123. Monthly direction sums and total disagreement counts/rates remain unchanged.
- Chainlink feasibility: Polymarket RTDS exposes live BTC/USD TWAP30/60 updates without credentials, but has no snapshot/history/replay. Direct Data Streams history requires authorized credentials; no local credentials or exact target TWAP FeedIDs were found, and historical retention is undocumented. The cached regular BTC/USD stream is the wrong feed and too short. No report requests were made; subscription cost is not published. Next useful step is to confirm the two TWAP FeedIDs, history entitlement, and written pricing for the 43-market sample before any request.
- Report: [settlement-regime disagreement analysis](../reports/btc_preopen/btc_discrepancy_regimes_20261023.md). [Saved changelog excerpt](../reports/btc_preopen/sources/polymarket_predictions_changelog_capture_20261023.md). [Deterministic 43-market sample manifest](../reports/btc_preopen/btc_discrepancy_regimes_20261023_sample_manifest.csv). Full local row-level assignment ledger and summary tables are under `data/analysis/polymarket/BTC/btc_discrepancy_regimes_20261023/`.
<!-- BTC_DISCREPANCY_REGIMES_20261023_END -->

<!-- BTC_CANDIDATE_SETTLEMENT_REGIMES_20261023_BEGIN -->
## Frozen A/B/C/D quality by historical settlement rule - 2026-10-23

- Status: completed retrospective scoring of the saved common A/B/C/D predictions against the existing official Gamma outcomes and Binance proxy labels. No fitting, refit, calibration, threshold/policy change, Chainlink retrieval, book replay, or economic recomputation.
- Common mask: 79,650/79,650 valid official labels, all four ensemble predictions finite, unique `(condition_id, market_start_utc)` keys, and exact one-to-one assignment join. Counts reconcile to confirmation 51,430 and holdout 28,220. The 79,650 rows split into confirmation/single-price 51,430; holdout/single-price 10,654; holdout/TWAP30 2,016; and holdout/TWAP60 15,550. Seven pages have direct rule evidence; the other 79,643 assignments remain calendar-based. Unknown/conflict count is zero under the supplied boundaries.
- Point results on Gamma: B improves A in confirmation single-price (+0.000056 LL) and TWAP60 (+0.000063), but not holdout single-price (−0.000010) or TWAP30 (−0.000178). In TWAP60 D−B is +0.000020 LL, +0.000010 Brier, and +0.000305 AUC, but all pointwise paired 95% intervals include zero. Regime ranking varies; the label-switch decomposition shows disagreement rows account for the apparent TWAP60 D−B sign change. These results are retrospective and not causal.
- Uncertainty: 2,000 paired circular three-day UTC block replications per group; same resamples across models and both targets, without blocks crossing groups. TWAP30 has only seven possible block starts / two non-overlapping blocks; TWAP60 has 54 days / 18 non-overlapping blocks. The sampled holdout is too short to resolve the small point differences.
- Existing execution ledger: 1,143 validated markets, all confirmation/single-price (2.22% of that group), and zero in holdout single-price, TWAP30, or TWAP60. Earlier +$28.01 B and +$22.66 D economics do not evaluate the current TWAP60 rule. Missing TWAP60 book history does not block the saved-prediction metrics.
- Next step: retain the frozen procedures and collect a pre-registered, no-order TWAP60 shadow sample for at least 180 complete UTC days with Gamma labels, market identity, predictions, and contemporaneous book availability; score it without fitting or policy changes.
- Report: [settlement-regime A/B/C/D quality assessment](../reports/btc_preopen/btc_candidate_settlement_regimes_20261023.md). Extension runner: [saved-ledger analysis](../scripts/research/btc/models/extend_btc_candidate_attribution_regimes_20261023.py). Local market-level table, paired intervals, target-shift attribution, weekly/monthly diagnostics, calibration bins, member metrics, coverage, and manifest are under `data/analysis/polymarket/BTC/btc_candidate_settlement_regimes_20261023/`.
- Runtime: 68.5 seconds active; sampled peak working set 727,691,264 bytes (694 MiB). No Chainlink API or book archive was accessed.
<!-- BTC_CANDIDATE_SETTLEMENT_REGIMES_20261023_END -->

<!-- BTC_CANDIDATE_POLYMARKET_TARGET_20261023_BEGIN -->
## Official Polymarket target assessment of frozen BTC A/B/C/D — 2026-10-23

- Status: completed saved-prediction scoring for run ce108d91f777f7cb861d344f29bc0442f0fa818008cf99c3e62194874456530b on official Gamma outcomes. No fit, refit, calibration, ESN search, live activation, or order submission.
- Confirmation: 105,117 predictions, 51,457 exact Gamma matches, 51,430 official labels. Holdout: 28,223 predictions, 28,221 matches, 28,220 official labels. Binance-proxy disagreement rates are 3.85% and 7.84% respectively.
- B−A log-loss point deltas are +0.000055587 confirmation and +0.000018034 holdout. D−B is −0.000043842 confirmation and +0.000076370 holdout. All Bonferroni-adjusted primary 97.5% intervals cross zero on full and T−59-qualified samples.
- T−59 provenance-qualified two-sided full-$5 samples: 5,609 confirmation and 17,564 holdout. Exact saved T−60 source exists only Apr 15–May 18; 4,066 rows pass fixed-$5 checks, and the common T−60/T−59 economic sample is 1,143 confirmation markets and zero holdout markets.
- Sparse confirmation diagnostic: independent $5 PnL A −$108.80, B +$28.01, C +$20.42, D +$22.66. D differs from B on 86/1,143 decisions; changed participation contributes −$5.35 versus B. Self-financing $100 ending cash/equity is A $4.58 (139 signals rejected for insufficient cash), B $128.01, C $120.42, D $122.66 under idealized settlement release. No holdout economic result is available; these are not full-coverage execution findings.
- The economic result assumes saved A/B/C/D probabilities were available at T−60; their per-prediction runtime timestamps are absent. T−60 source stores best ask and size, not full ladders, and only single-level $5 fills are repriced. This assessment does not establish live readiness.
- The earlier CLOSED_BLOCKED_DATA_AND_RAW_PROVENANCE and blocked_missing_dynamic_history gates remain active for the separate dynamic-history/RAW OOF experiment. They do not block scoring saved predictions against available Gamma labels, but remain relevant to historical raw-source completeness and live claims.
- Report: [official Polymarket target assessment](../reports/btc_preopen/btc_candidate_polymarket_target_20261023.md). Protocol: [frozen v3 manifest](../reports/btc_preopen/btc_candidate_polymarket_target_20261023_v3_manifest.json). Local quality tables, matched markets, execution decision ledger, portfolios, and daily PnL are under data/analysis/polymarket/BTC/btc_candidate_polymarket_target_20261023/.
- Runtime: 101.62 seconds; sampled peak working set 1.80 GiB. No full replay or data fetch was run.
<!-- BTC_CANDIDATE_POLYMARKET_TARGET_20261023_END -->

<!-- BTC_CANDIDATE_HOLDOUT_20261022_BEGIN -->

## BTC candidate freeze and historical robustness scorer - 2026-10-23

- Status: approved two-window frozen evaluation completed. Both periods were scored using existing fit-core bundles; no refit, tuning, test-period calibration, live activation, orders, or economic backtest occurred.
- Frozen procedures and prior development results are preserved: A=BASE70, B=BASE70+simple memory PCA8, C=BASE70+ESN PCA8, D=BASE70+memory+ESN. The development raw replay covered 2,660,546 rows through 2025-06-30T23:58Z; all 70 BASE features matched on 2,649,226 common rows with maximum error 0, memory/ESN PCA8 matched exactly, and member prediction replay error stayed within 5.41e-8. No refit or search was done for this assessment.
- Prior development cost evidence remains: full raw replay plus frozen prediction 225.08s and 17.28 GiB peak working set; BASE64 builder 119.78s; dynamic representations 71.38s; 2,000-replicate bootstrap benchmark 26.95s on 52,120 rows. Full BASE70 one-candle incremental latency remains unmeasured. See the [development replay](../reports/btc_preopen/btc_candidate_holdout_20261022_development_replay.json) and [candidate freeze report](../reports/btc_preopen/btc_candidate_quality_freeze_20261022.md).
- The baseline feature Parquet has no optional `UM_BTCUSDT_Close`; the frozen ESN builder used its stored `futures_index_basis_rel_1m` fallback, matching the prior development raw stream. This was a source-schema alignment, not a model change.
- Findings: B-A delta LL is +0.000065819 in confirmation and +0.000058329 in holdout; D-B is +0.000068634 and +0.000032457. All Bonferroni-adjusted primary intervals include zero. The point signs persist, but the holdout D-B magnitude is smaller. These are retrospective robustness results on previously exposed periods, not fresh independent confirmation or evidence of profitability.
- Coverage: confirmation expected 105,120 decisions, 105,118 with complete features, 105,117 in the common mask; holdout 28,223 expected, complete and scored. Exact Binance USD-M source completion added 141,113 minutes through 2026-10-06 23:52 UTC; all source checks and 141,113-row overlapping OHLC comparisons passed.
- Full report: [frozen candidate historical robustness assessment](../reports/btc_preopen/btc_candidate_holdout_20261022.md). The existing development replay and freeze results remain unchanged.
- Usage record: run identity `ce108d91f777f7cb861d344f29bc0442f0fa818008cf99c3e62194874456530b` under `data/analysis/polymarket/BTC/btc_candidate_holdout_20261022/`; immutable pre-read manifest, append-only attempts, source manifest, prediction/eligibility artifacts and checksummed period checkpoints are retained there. No separate usage registry file exists; these run records and this central status are the protected-period ledger.
- Provenance: scoring code `cf572c495e683860cd8ae52764a4b2deb4231257`, config hash `17c738692df5727a6eebf016c476b3c76f2594fdc9519938a4c95112bcbac2c5`, protocol hash `1bea1271c9d0a7ae71fb1d1b9d31f5a2097371de960459c0affe8205e0abca04`; final manifest recovery was fixed and verified in commit `262b7d0`. Binance raw payloads and generated Parquets remain local and untracked.
<!-- BTC_CANDIDATE_HOLDOUT_20261022_END -->


<!-- BTC_MARKET_MICROSTRUCTURE_DESIGN_20261019_BEGIN -->
## Zamknięcie oceny BASE70 i projekt mikrostruktury — 2026-10-19
- RAW BASE70 ma historyczny sygnał predykcyjny, ale holdout nie wykazał dodatniej ekonomii po kosztach.
- M1 poprawił ogólną jakość prawdopodobieństw, lecz miał ujemny PnL i nie kwalifikuje się do przyjęcia przy obecnej polityce.
- Średni `|PnL−EV|` pojedynczych filli pozostaje wyłącznie statystyką opisową; zależy od losowości wypłat i składu transakcji, więc nie jest samodzielną miarą kalibracji.
- Nie planować dalszych wariantów miksu prognoz, progów ani seedów.
- Przygotowano jeden projekt kontrolny z mikrostrukturą i RAW BASE70. Tabela: 21 970 wierszy OOF, 7 010 kompletnych wierszy cech; bez etykiet holdoutu. Bez treningu i bez nowej oceny holdoutu.
- Raport: `reports/btc_preopen/btc_market_microstructure_design_20261019.md`; konfiguracja: `configs/research/btc_market_microstructure_design_20261019.json`; stan: `design_complete_no_training`.
<!-- BTC_MARKET_MICROSTRUCTURE_DESIGN_20261019_END -->

## BTC market–microstructure interaction development — 2026-10-19

- Status: completed as a development-only exploratory test. Protocol v2 was frozen before fitting; exactly two logistic fits were run (C and X), with no additive challenger, BASE70 retraining, generator training, archive replay, or holdout evaluation.
- Fit used 1,927 released labels through the strict pre-test boundary. Evaluation used 5,082 labeled rows over 31 observed days; only 18 input-qualified rows fell after June 12. The original-archive pilot checked only 2026-06-13T12, 2026-06-20T12, and 2026-06-28T12; all 137,377,951 source rows had zero exact market matches to the frozen index before time filtering. This explains those three sampled empty hours, not the other 381 hours. Historical source bytes remain unverifiable. See the [three-hour empty-partition provenance audit](../reports/btc_preopen/btc_empty_partition_provenance_20261019.md).
- Crossed books were audited against the existing replay semantics and validity checks. The replay applies BUY changes to bids and SELL changes to asks while preserving side-specific source order; crossed quotes remain excluded and validation was not relaxed.
- X did not improve on C: X−C log-loss was +0.012049 (paired 95% 3-day UTC block CI +0.002681 to +0.025441). X also underperformed MARKET by +0.018662 (CI +0.006281 to +0.036709). C, X, and MARKET produced no orders at the frozen 1% EV hurdle. RAW's restricted existing ledger had 782 settled fills and $229.60 PnL; this is a reference result, not the X strategy result.
- Report: [microstructure interaction development](../reports/btc_preopen/btc_market_microstructure_development_20261019.md). Frozen protocol, runner, tests, report, and manifest are versioned; models, scalers, predictions, bootstrap, and ledgers remain in the local ignored data directory. No further automatic experiment or holdout scoring is planned.

<!-- BTC_MARKET_BASE70_FROZEN_HOLDOUT_20261019_BEGIN -->
## Zamrożony transfer RAW BASE70 M0/M1 — 2026-10-19
- Status: `completed`; wspólny holdout ma 24,737 prognoz, jakość na 24,735 oficjalnych etykietach.
- M1−M0 Δ log loss `-0.000076`; M1−RAW `-0.000940`. Zobacz sparowane przedziały w raporcie.
- Settled PnL na wspólnym kalendarzu: M1 `$-446.52`, RAW `$-546.22`; współczynniki zamrożone przed oceną.
- Raport: `reports/btc_preopen/btc_market_base70_frozen_holdout_20261019.md`; manifest: `reports/btc_preopen/btc_market_base70_frozen_holdout_20261019_manifest.json`; konfiguracja: `configs/research/btc_market_base70_frozen_holdout_20261019.json`.
<!-- BTC_MARKET_BASE70_FROZEN_HOLDOUT_20261019_END -->



<!-- BTC_MARKET_BASE70_INCREMENTAL_20261019_BEGIN -->
### RAW BASE70 ponad prognozę rynku - 2026-10-19
- Status: `completed`; wspólna jakość: `9694` wierszy development.
- M1-M0 log loss: `-0.00049179` (95% CI `[-0.0007783997527626207, -0.00020914301907020173]`).
- PnL M1: `$49.23`; M0: `-$20.54`; RAW: `$319.78` na tym samym kalendarzu.
- M1−M0 paired PnL: `$69.77`; 95% CI sumarycznego PnL `-$40.15` do `$197.28`.
- Audyt ledgerów po eksperymencie: `$5` to notional zakupu; M0 wydał `$20.54` gotówki na `$20.00` notionalu. PnL settled uzgodniono z przepływami dla bieżących, development i historycznych ledgerów; naruszeń limitu straty: `0`.
- Opłaty V1 potrącane w tokenach raportuje się przez ekwiwalent USD informacyjnie; V2 cash fees zwiększają wypływ i są liczone raz. Nie zmieniono stawek, decyzji ani wykonań.
- Manifest: `data/analysis/polymarket/BTC/btc_market_base70_incremental_20261019/run_manifest.json`; raport: `reports/btc_preopen/btc_market_base70_incremental_20261019.md`.
<!-- BTC_MARKET_BASE70_INCREMENTAL_20261019_END -->
<!-- BTC_ZV_ABLATION_20261018_BEGIN -->
### BTC pre-open Z/V ablation - 2026-10-18
- Updated UTC: 2026-10-18T09:45:50.013019+00:00.
- Status: completed; active stage: none.
- Completed stages: cv_BASE64, economics_and_uncertainty, freeze, quality_comparison, report.
- Next step: Comparison complete; review the report and saved artifacts.
- Run manifest: data/analysis/polymarket/BTC/btc_preopen_zv_ablation_20261018/run_manifest.json.
<!-- BTC_ZV_ABLATION_20261018_END -->
<!-- BTC_RETURN_REGRESSION_STATUS_BEGIN -->
### Return-regression experiment checkpoint
- Updated UTC: `2026-10-17T00:48:23+00:00`.
- Status: `completed`; active stage: `none`.
- Completed stages: `target_validation, smoke, cost_estimate, single_huber_study, final_fit, causal_development_comparison, frozen_holdout_quality, snapshot_economics, report`.
- Next action: none; the report, targeted tests, commit, and push are complete.
- Run manifest: `data/analysis/polymarket/BTC/btc_preopen_return_regression_20261017/run_manifest.json`.
<!-- BTC_RETURN_REGRESSION_STATUS_END -->
<!-- BTC_TAKER_FLOW_20261018_BEGIN -->
### BTC taker-flow experiment - 2026-10-18
- Updated UTC: `2026-10-18T00:56:08.071835+00:00`.
- Status: `completed`; active stage: `none`.
- Completed stages: `common_rows, cv_B0, cv_B1, download_binance, flow_features, quality_and_economics, report`.
- Next step: `Experiment complete; review the report and saved artifacts.`.
- Run manifest: `data/analysis/polymarket/BTC/btc_preopen_taker_flow_20261018/run_manifest.json`.
<!-- BTC_TAKER_FLOW_20261018_END -->
<!-- BTC_BASE70_INFORMATION_20261018_BEGIN -->
### BASE70 information value comparison - 2026-10-18
- Updated UTC: `2026-10-18T11:15:10.842775+00:00`.
- Status: `completed`; active stage: `none`.
- Completed stages: `common_predictions, economics_HALF, economics_PLATT, economics_PRIOR, economics_RAW, economics_summary, execution_calendar, quality_and_bootstrap, report`.
- Next step: `Experiment complete; no follow-up experiment is started automatically.`.
- Run manifest: `data/analysis/polymarket/BTC/btc_base70_information_value_20261018/run_manifest.json`.
<!-- BTC_BASE70_INFORMATION_20261018_END -->
<!-- BTC_BASE70_SEED_STABILITY_20261018_BEGIN -->
### BASE70 seed stability and equal-weight ensemble - 2026-10-18
- Updated UTC: `2026-10-18T11:51:32.887179+00:00`.
- Status: `completed`; active stage: `none`.
- Completed stages: `common_predictions, economics_ENSEMBLE, economics_SEED_20261016, economics_SEED_20261017, economics_SEED_20261018, economics_SEED_20261019, economics_SINGLE, economics_summary, execution_inputs, quality, report, source_verification, training`; new fits: `40/40`.
- Next step: `Resume downstream quality and economic analysis using the 40 verified saved fits.`.
- Run manifest: `data/analysis/polymarket/BTC/btc_base70_seed_stability_20261018/run_manifest.json`.
<!-- BTC_BASE70_SEED_STABILITY_20261018_END -->
<!-- BTC_BASE70_FULL_FEATURES_20261018_BEGIN -->
### BASE70 FULL_FEATURES experiment - 2026-10-18
- Updated UTC: `2026-10-18T12:50:40.470461+00:00`.
- Status: `completed`; active stage: `none`.
- Completed stages: `common_predictions, economics_ENSEMBLE, economics_FULL_FEATURES, economics_SINGLE, economics_summary, execution_inputs, quality, report, source_verification, training`; challenger folds: `10/10`.
- Next step: `Experiment complete; review the separate probability-quality and after-cost economic results. Do not start another experiment automatically.`.
- Run manifest: `data/analysis/polymarket/BTC/btc_base70_full_features_20261018/run_manifest.json`.
<!-- BTC_BASE70_FULL_FEATURES_20261018_END -->
<!-- BTC_BASE70_RECENT365_20261018_BEGIN -->
### BASE70 RECENT365 comparison - 2026-10-18
- Updated UTC: `2026-10-18T13:10:33.565960+00:00`.
- Status: `completed`; active stage: `none`; challenger folds: `10/10`.
- Next step: `Review the single RECENT365 comparison; do not extend to another window automatically.`.
- Run manifest: `data/analysis/polymarket/BTC/btc_base70_recent365_20261018/run_manifest.json`.
<!-- BTC_BASE70_RECENT365_20261018_END -->
# BTC research execution status
<!-- BTC_BASE70_CAPACITY_TUNING_20261019_BEGIN -->
### BASE70 capacity tuning — 2026-10-19
- Status: `completed`; completed configurations: `17`; started configurations: `18/32`.
- CV work: `530` completed fold fits, `540` started; study time `1681.2/1800 seconds`.
- Next step: No refit or holdout evaluation is authorized by this study.
- Report and manifest: `reports/btc_preopen/btc_base70_capacity_tuning_20261019.md`, `reports/btc_preopen/btc_base70_capacity_tuning_20261019_manifest.json`.
<!-- BTC_BASE70_CAPACITY_TUNING_20261019_END -->
Updated: 2026-10-19 (Europe/Warsaw)

## RAW BASE70 EV–PnL attribution — 2026-10-19

- Status: `completed`; saved RAW decisions, T-60 valuations, T-59 ledgers, and frozen shared bootstrap draws only. No forecasts were regenerated, no archive was replayed, and no policy was changed.
- Reconciled development: 1,038/1,038 settled fills, +$267.44 PnL versus +$279.60 T-60 EV. Holdout: 3,738 fills, 3,737 settled and one unresolved; -$546.22 PnL versus +$1,242.61 EV.
- Holdout gap decomposition: A execution -$24.53, B Binance outcome residual -$1,525.57, C official-minus-proxy -$238.73. The 1–2%, 2–4%, and ≥4% policy-selected bins had official y-p of -1.6%, -2.6%, and -7.4%; market midpoint p_market had better point log loss, Brier, and AUC on those selected holdout fills.
- Holdout pre-fee gross PnL was +$131.14; engine fees reduced it by $677.36 to -$546.22. The historical holdout was previously exposed, so these results are retrospective, not independent confirmation.
- Runtime: 94.53 seconds; sampled peak process RSS: 0.47 GiB. The report includes the monthly and UP/DOWN decomposition, fixed EV bins and paired 3-day bootstrap intervals, target disagreements, quality comparison, fee accounting, and availability funnel.
- Report: [RAW BASE70 EV–PnL attribution](../reports/btc_preopen/btc_base70_ev_pnl_attribution_20261019.md). Frozen source/specification manifest: `reports/btc_preopen/btc_base70_ev_pnl_attribution_20261019_manifest.json`. Run manifest and tables: `data/analysis/polymarket/BTC/btc_base70_ev_pnl_attribution_20261019/run_manifest.json`.
- Next action: none; do not start a follow-up experiment or change policy from this retrospective result.

## BTC BASE70 vs BASE64 frozen RAW holdout check - 2026-10-18

- Status: `blocked_missing_local_holdout_taker_flow_data`; protocol and model fits are frozen, but the historical holdout has not been scored.
- Frozen interval: `2026-07-01` through `2026-10-06` inclusive; data cutoff `2026-10-07T00:00:00Z`. The holdout was exposed in earlier work.
- BASE64: ordered 64-feature Z/V comparison model, 25 iterations; fit time 4.48 seconds; sampled peak process working set 5.38 GiB.
- BASE70: the same 64 features plus six raw Z/V features, original SINGLE configuration, 31 iterations; fit time 4.17 seconds; sampled peak process working set 6.23 GiB.
- Both fits used the shared 3,174,805 development rows, including 634,957 decision rows, the same target and weight hash, and no holdout rows. Model hashes and local checkpoints are in the run manifest.
- Blocker: local taker-flow features end at `2026-06-30T23:59:00Z`; local UM BTCUSDT klines with `quote_volume` and `taker_buy_quote_volume` are absent for `2026-10-02` through `2026-10-06`. No data was downloaded or approximated.
- No holdout predictions, quality scores, ledgers, or economic results were generated. Resume from the two verified model checkpoints after the missing local raw klines are available.
- Report: [BASE70 vs BASE64 frozen RAW holdout check](../reports/btc_preopen/btc_base70_raw_holdout_20261018.md). Versioned manifest: `reports/btc_preopen/btc_base70_raw_holdout_20261018_manifest.json`.

<!-- BTC_FULL_DEVELOPMENT_RUN_STATUS_BEGIN -->
### Full-development run checkpoint
- Updated UTC: `2026-10-16T18:11:03.538600+00:00`.
- Status: `completed`; no active pipeline stage.
- Completed stages: `model_pipeline, holdout_evaluation`.
- Trial checkpoint: `VP 96/96 complete; RP 77/96 complete and 19 pruned; main model 22/60 complete and 38 pruned; 0 trial errors`.
- Recovery history: the first pipeline attempt failed in `feature_selection` with `KeyError: 'k'`; the error remains in the run manifest and logs. The resumed attempt completed feature selection and every downstream stage, then holdout evaluation completed.
- Results: [full-development fit and holdout comparison](../reports/btc_preopen/btc_preopen_full_development_fit_20261016.md).
- Next action: `No further run is active; holdout results are descriptive and closed to model or policy changes.`
- Run manifest: `data/analysis/polymarket/BTC/btc_preopen_full_development_fit_20261016/run_manifest.json`.
<!-- BTC_FULL_DEVELOPMENT_RUN_STATUS_END -->

## 2026-10-16 scope correction

The old five-pipeline run was controlled-interrupted in `D:\Cloud\filips19\github\5min_up_down_pred` at `2026-10-16T02:18:52Z` after confirming PID `25464` ran `run_btc_preopen_vp_rp_tuning.py` from this repository. The process exited cleanly; no other process was stopped. Its root and active nested manifests are `interrupted_scope_change`, so the old launcher cannot continue later folds.

The last completed nested stage was `final_feature_dataset`. Base indicators were signature-verified and reused; volume profile completed 96/96 trials (96 COMPLETE), reaction profile completed 96 trials (88 COMPLETE, 8 PRUNED, no errors), and target weights plus the final candidate feature dataset completed. Feature ranking completed, followed by 9 of 11 coarse top-k evaluations through `k=256`; `k=512` was not checkpointed and no Optuna trial was active at interruption. No main-model tuning study started. The interrupted trial databases, checkpoints, stage outputs, and source hashes remain in the old output directory.

The replacement is one full-development pipeline with chronological internal CV and one descriptive historical holdout evaluation. It uses the frozen cutoff and policy, conditional development-CV calibration predictions, and the existing T-60/T-59 snapshots. See [the new procedure and cost estimate](BTC_FULL_DEVELOPMENT_PIPELINE_20261016.md); the old multi-pipeline plan remains below as history.

## Latest execution checkpoint — 2026-10-12 14:14 (Europe/Warsaw)

- The causal T−60/T−59 book replay is complete: 50,184 markets and 521,429,475 events across all 4,137 archive partitions. The replay resumed from partition 3,372 and verified snapshot integrity and provenance.
- Development walk-forward is complete: calibration seed plus folds A, B, and C. Calibration used 52,127 earlier-fold OOF rows, excluded holdout, and ended at label availability `2026-06-30T23:55:00Z`. Fold C evaluated all 17 target-weight candidates before feature selection and tuning.
- The development policy was frozen before holdout evaluation: 5% of free cash, no dollar cap, 0.5% minimum net-EV hurdle, hold to settlement. From $100 it made 2,458 trades and $12,985.38 turnover, paid $1.02 estimated fees, and ended at $40.17 (−$59.83 PnL). No holdout outcomes were used for selection.
- Evaluated holdout run `794a69e369a3f82d` completed on the frozen model profile and data through `2026-10-07T00:00:00Z`. It trained on 3,186,140 rows, evaluated 40 tuning trials, selected 48 features and decision weight `0.29`, and produced 28,224 predictions. Pipeline elapsed time was 12,690.2 s, including 270.2 s bundle verification. Bundle SHA-256: `4820e23493efb1743863b58b411352006a71ff7ce8c66068c17c8c88e65e4583`; bundle freeze: `41929b5388b20754fe28b6d313461a6b57278784f4a7830d0ba8e09130a0b039`; development policy freeze: `c539987f89b409dd340927edda6eb393098647877682e5eaf914f8b1147a75fc`.
- The first portfolio attempt exposed a calendar-join bug: final-model holdout predictions have no OOF `fold_id`. The join now labels them `evaluated_holdout_model` and retains OOF provenance. Four focused `test_btc_preopen_research.py` tests pass. Resume verified and reused the frozen policy and model bundle without rerunning selection or training.
- Holdout portfolio, accounting audit, and seven-point adverse-price sensitivity completed for all three policies. From separate $100 accounts: selected `free_cash_5pct_ev_0.5000pct` — 138 trades, $420.96 turnover, $25.60 ending cash (−$74.40 PnL), 75.67% max drawdown; `fixed_5_usd_control` — 109 trades, $545.00 turnover, $4.77 ending cash (−$95.23), 95.77% drawdown; `free_cash_5pct_control` — 155 trades, $540.38 turnover, $24.95 ending cash (−$75.05), 77.37% drawdown. The selected-policy accounting audit passed. Its sensitivity result reports no positive baseline edge.
- The completed research manifest is under `data/analysis/polymarket/BTC/preopen_research_20261011_full_compute20_retry/`. Final report: [btc_preopen_research_20261011_full_compute20_retry.md](../reports/btc_preopen/btc_preopen_research_20261011_full_compute20_retry.md), SHA-256 `f94a9021877a0a8bb4c1e3746aabe8232248686d6cf0c0e2f07e7ad2632f2693`. Deployment refit remains a separate prepared workflow and was not run; live trading remains disabled.

## Objective

Implement and evaluate the decisions in [BTC_RESEARCH_CONTRACT.md](BTC_RESEARCH_CONTRACT.md): causal development-only walk-forward selection, corrected quote/depth execution, frozen BTC 5-minute holdout evaluation, and a separately resumable pre-live refit procedure. Live trading remains disabled.

## Frozen local inputs

- Development market starts: `< 2026-07-01T00:00:00Z`.
- Holdout market starts: `>= 2026-07-01T00:00:00Z` and `< 2026-10-07T00:00:00Z` for the currently verified archive snapshot.
- Existing verified T-59 source manifest: `data/analysis/polymarket/BTC/preopen_v1/t59_reassessment_20261008/pmxt_extended/archive_manifest.json`; 50,184 Gamma-confirmed market starts and 84,331 calendar slots, starting `2025-12-18T04:25:00Z`. Preserve its source-part hashes and coverage gaps.
- The BTC price source and model-ready dataset each have 3,321,148 minute rows. The raw hybrid candle file ends at `2026-10-02T18:00:00Z`; a complete price-proxy holdout through the market cutoff requires only the missing 6,119 minute rows through `2026-10-06T23:59:00Z` (the last target label becomes available at the exclusive cutoff).
- The verified market index has 50,183 official outcomes among 50,184 markets. It spans `2026-04-15T17:05:00Z` through `2026-10-06T23:55:00Z`.
- The existing historical Polymarket experiment and pre-open holdout reports used prior boundaries/filters. They are not results for this contract.
- A separate cutoff-complete price file now exists at `data/datasets/raw/BTC/BTCUSD_INDEXVOL_UM_BTCUSDT1m_research_cutoff_20261007.csv`. Its original source hash is `0a97ce5f4c2d57f6788e112c432b55b41e71be246efc5cc37cb12e8b26e2a1d9`; it appends exactly 6,119 UTC minutes from Oct 2 18:01 through Oct 6 23:59, with continuity verified. The extended file hash is `130e415b2e092a09caba773aed7b4f717d3b2b0d7aede658ba8e85901da91022`. The original CSV remains unchanged.

## Completed

- Read repository instructions, performance guidance, and current BTC experiment documentation.
- Confirmed branch `main`, upstream `origin/main`, clean initial working tree, and no staged user changes.
- Confirmed the prior verified book replay/checkpoint and its local cutoff; no broad archive download or training run started.
- Recorded the binding research decisions in `docs/BTC_RESEARCH_CONTRACT.md`, linked it from `AGENTS.md` and `README.md`, and pushed that documentation commit.
- Changed the entry replay to capture causal T-60 decision and T-59 execution snapshots in one resumable chronological pass. Portfolio side and stake selection use T-60 information; T-59 is used only for FAK execution, with one second between nominal decision and prediction availability.
- Removed ask-age eligibility rejection. Unknown depth is priced as an explicitly marked top-of-book proxy; verified book depth uses VWAP and permits the configured FAK partial-fill behavior.
- Audited earlier exits: active bids persist until change, a documented missing hourly partition clears them, and age remains descriptive. No live configuration was changed.
- Focused regression suites passed: 29 T-59 reassessment tests, 22 economic-replay tests, 6 exit-quote tests, and 24 continuation-policy tests. Changed modules compile and `git diff --check` passes.
- Added a resumable full-pipeline chronological walk-forward runner with a calibration seed and three development policy folds; calibration pools contain only earlier-fold OOF rows whose labels were available at the fold boundary.
- Added a frozen-input research driver for the T-60/T-59 book replay, development-only policy comparison, evaluated holdout model freeze, portfolio controls, and price-slippage reporting.
- Added a separate resumable `deployment_candidate` refit script/config. It preserves the evaluated bundle, reuses development OOF calibration and the frozen development policy, fits the final model on all labels through the configured cutoff, and never enables live trading. The script has not been run.
- Filled the missing BTC minute tail through the frozen data cutoff and recorded the source hashes and exact appended interval above.
- New focused tests passed: 7 walk-forward/boundary tests, 3 research accounting/sensitivity tests, and 30 T-59 replay tests. Python compilation and `git diff --check` pass.

## Remaining separate workflow

- The research run and report are complete. The separate `python run_btc_preopen_deployment_refit.py` workflow remains prepared but unexecuted; it is not part of this holdout evaluation. Live trading remains disabled.

## Run and checkpoint record

- Replay started at 2026-10-11 00:57 Europe/Warsaw, was paused after 60/4,137 partitions at the user's request, and resumed at about 02:08. It then stopped with `BrokenProcessPool` after a worker exited abruptly. I verified the resumable checkpoint itself: `part_index=1307`, last partition `2026-06-08T03.parquet`, 1,308/4,137 partitions, 93,702,342 event rows, and 15,393/50,184 markets captured at both T-60 and T-59. The failure occurred in the next block; no model folds or portfolio stages started. No Windows resource-exhaustion/application error event was found. A separate user process `stage5_v2_block_acquire.py` with 8 workers was active near the failure and was left untouched. The replay worker limit is being reduced from 16 to 6 to leave CPU headroom; this does not reduce rows, markets, or replay precision. The checkpoint dependency identity does not include worker count, so it remains valid.
- Resource check: i7-13650HX (14 cores / 20 threads), 63.7 GiB RAM with about 50.2 GiB available, 437 GiB free on D:, RTX 4060 Laptop (8 GiB, about 6.4 GiB available). No Python jobs were active; GPU use was 1–2% with only desktop processes present.
- Replay profile: the largest local hourly partition has 1,312,439 event rows. A measured one-hour causal T-60/T-59 replay touched 109,038 BTC-market events across 12 markets in 38.3 s (34,310 archive rows/s including event filtering; 2,851 retained market events/s in the single-process shard). The full archive has 568,826,467 rows across 4,137 partitions. Budget 5–9 h for the fresh replay, with variance for process-pool and file-read costs.
- Training profile reference: the completed `nightly_v1/06dc69ccb35a63b3` run processed the same 3.32-million-minute scale and completed all configured stages in 7,220.9 s (2.0 h); five full, distinct causal pipeline runs imply about 10.5–13 h. Combined planning estimate is 15.5–22 h for replay and all five model runs, before the short policy/report stages.
- Final pre-run check (2026-10-11 00:57 Europe/Warsaw): no active Python process; 48.2 GiB RAM available of 63.7 GiB; D: had 436.1 GiB free in the immediately preceding disk check; RTX 4060 Laptop had 6,620 MiB free of 8,188 MiB at 4% utilization. The prior `s5.py` process exited before the run; it was left untouched.
- Replay resource sample before failure: 16 worker processes plus the parent (17 processes), 78.84 aggregate CPU seconds over 5 wall seconds (15.77 logical cores), 7.02 GiB resident memory; the RTX 4060 had 6,667 MiB free at 3% utilization. After the failure, 48.8 GiB RAM was available while the separate 8-worker process remained active. This event replay is CPU/disk bound. At the measured row throughput, roughly 4–6 h remain for replay after resume; partition sizes vary and the reduced worker limit may change throughput.
- Authorized workload: fresh causal replay over 4,137 archive partitions (up to 568,826,467 event rows), four chronological development pipeline runs plus one evaluated holdout run on the 3.327-million-minute price history, followed by development policy selection, three holdout portfolios, and the slippage grid. Initial end-to-end estimate was 15.5–22 h through model runs, plus the shorter policy and reporting stages; resume from verified checkpoints after interruption.
- Resume command: `python run_btc_preopen_research.py` (no CLI arguments). Replay, fold, policy, and holdout artifacts are isolated under `data/analysis/polymarket/BTC/preopen_research_20261011/` and keyed/verified by frozen hashes.
- Current measured workload estimate before execution: 5–9 hours for the fresh replay and 10.5–13 hours across the four walk-forward runs plus final holdout model run, about 15.5–22 hours total before portfolio/report stages. This estimate uses the measured 38.3-second one-hour replay and a completed 7,220.9-second full training pipeline on the matching data scale.
- Research implementation commit `f4424ca` and status checkpoints `dbd212e`, `0486a02`, `a3b65f3`, and `7055447` were pushed to `origin/main`; `7055447` records the worker-pool adjustment and latest failure.
- The worker-pool adjustment is now committed and pushed as `7055447` (`T59_REPLAY_WORKERS=6` plus session worker-count recording). The resumed replay verified the existing checkpoint at 1,308/4,137 partitions and has since advanced to 1,956/4,137 partitions, 118,267,383 archive rows, and 23,199 markets captured at both T-60 and T-59. A five-second local process sample showed all six replay workers consuming about 4.9 CPU seconds each; 41.6 GiB RAM remained free. The independent eight-worker acquisition job was left running. This full replay remains in progress.
- Replay checkpoint at 2026-10-11 03:35 Europe/Warsaw: 2,004/4,137 partitions, 125,323,762 archive rows, and 23,775/50,184 markets captured at both T-60 and T-59. The full replay remains in progress; no data range or precision was reduced.
- Resource checkpoint around 2026-10-11 03:41 Europe/Warsaw: a separate `stage5_v2_block_acquire.py --export-only` process reached 43.3 GiB and left 3.4 GiB free, so the replay was interrupted cleanly after its atomic checkpoint at 2,232/4,137 partitions (135,060,696 rows; 26,510 paired captures). The export then ended; a separate `stage5_v2_panel.py` process uses about 28.4 GiB with 23.6 GiB free. The replay resumed from 2,232 with six workers and advanced to 2,244/4,137 partitions and 26,654 paired captures. No unrelated process was terminated, and no replay scope or precision was reduced.
- The replay was later interrupted cleanly at its atomic checkpoint after partition 2,280/4,137 (142,380,722 rows; 27,086 paired captures). The active unrelated `stage5_v2_panel.py` process fluctuated between 6.0 and 46.5 GiB resident memory; one 5-second sample left only 5.5 GiB free. Replay is currently stopped with its checkpoint preserved while that process runs; no other process was terminated.
- The panel process exited, and the replay resumed from partition 2,280 with six workers. Checkpoint at 2026-10-11 04:34 Europe/Warsaw: 2,400/4,137 partitions, 158,981,041 rows, and 28,526/50,184 markets captured at both T-60 and T-59. The only active Python workload in the resource check was this replay; 42.6 GiB RAM was free.
- Replay checkpoint at 2026-10-11 04:58 Europe/Warsaw: 2,616/4,137 partitions, 199,117,294 archive rows, and 31,118/50,184 markets captured at both T-60 and T-59. Six replay workers remain configured; a five-second local Python process sample measured 4.79 logical CPU cores in use out of 20, with 39.6 GiB RAM free. The replay remains in progress with the full archive scope.
- Replay checkpoint at 2026-10-11 05:04 Europe/Warsaw: 2,652/4,137 partitions, 205,940,418 archive rows, and 31,550/50,184 paired T-60/T-59 captures. After stopping at the atomic 2,628 checkpoint, the replay resumed with 14 workers, matching the machine's 14 physical cores (20 logical processors); no rows, features, precision, or replay semantics changed. Two comparable 14-worker blocks processed 2,242,570 rows in 53.3 s and 2,308,032 rows in 50.7 s, versus 2,272,522 rows in 77.4 s in the prior six-worker block: about 43.8k vs 29.4k rows/s (+49%). A five-second sample varied between blocks at 4.35 logical-processor equivalents; 41.0 GiB RAM remained free.
- Replay checkpoint at 2026-10-11 05:13 Europe/Warsaw: 2,808/4,137 partitions, 227,930,750 archive rows, and 33,422/50,184 paired T-60/T-59 captures. The replay resumed from 2,748 with 20 worker processes (14 physical cores / 20 logical processors). In this 60-partition interval, 4,498,222 rows took 129.8 s (2.16 s/partition; 34.7k rows/s); two 20-second process samples averaged 8.97 and 11.64 logical-processor equivalents, with about 41 GiB RAM free. The preceding 14-worker interval had denser partitions (about 154k vs 75k rows/partition), so rows/s is not directly comparable; 20 workers use more SMT capacity without memory pressure.
- Replay checkpoint at 2026-10-11 05:28 Europe/Warsaw: 3,000/4,137 partitions, 253,719,133 archive rows, and 36,542/50,184 paired T-60/T-59 captures. The latest 12-partition block contained 1,964,306 rows and took 110.6 s. Five-second samples during this dense block measured 18.46 and 18.63 logical-processor equivalents with 20 workers; the machine has 14 physical cores and 20 logical processors, with 40.7 GiB RAM free. Full replay scope remains unchanged.
- Replay checkpoint at 2026-10-11 05:51 Europe/Warsaw: 3,120/4,137 partitions, 273,491,003 archive rows, and 37,982/50,184 paired T-60/T-59 captures. The 20-worker pool then failed with BrokenProcessPool; the saved checkpoint was intact, no Python worker remained, 53.2 GiB RAM was free, and Windows had no matching application or resource-exhaustion event. The cause is unconfirmed. Replay resumed from this checkpoint with 14 workers (all physical cores); a post-resume five-second sample measured 12.08 logical-processor equivalents with 46.2 GiB RAM free. No data scope or replay semantics changed.
- Replay checkpoint at 2026-10-11 06:09 Europe/Warsaw: 3,204/4,137 partitions, 286,998,822 archive rows, and 38,990/50,184 paired T-60/T-59 captures. Resumed with 14 workers after the unexplained 20-worker pool exit at 3,120. A concurrent Stage 5 trader-cost preparation now uses 17.3 GiB and acquisition uses about 1.05 GiB; 25.5 GiB RAM remained free. A five-second process sample measured replay 6.24, acquisition 4.77, and trader-cost 0.5 logical-processor equivalents (total about 11.5/20). Both user workloads were left untouched; replay continues with the full archive.
- Replay pause at 2026-10-11 06:18 Europe/Warsaw: clean atomic checkpoint after 3,240/4,137 partitions (292,984,975 rows; 39,422 paired T-60/T-59 captures; last partition 2026-08-30T14.parquet). Several concurrent Stage 5 jobs were active; free RAM fell to 11.3 GiB, so only the BTC replay was interrupted. After its workers exited, free RAM recovered to 21.5 GiB. Stage 5 processes were left untouched; resume from this checkpoint when headroom is adequate.

- Replay resumed from the verified 3,240/4,137 checkpoint after free RAM measured 28.3 GiB. The configured process pool has 14 workers (14 physical cores; 20 logical processors). The first resumed checkpoints are 3,252 (294,917,525 source rows; 39,566 paired captures) and 3,264 (296,293,876 rows; 39,710 paired captures). Replay process-tree RSS stabilized around 6.4 to 6.9 GiB. Free RAM briefly dipped during startup while Stage 5 trader-cost preparation grew, then measured 17.0 to 17.6 GiB over later samples. A 10-second CPU sample measured 15.1 logical-processor equivalents for replay and 4.1 across the concurrent Stage 5 acquisition and trader-cost jobs (about 19.2/20 combined); those jobs were left untouched. Full archive scope and replay semantics are unchanged.

- Replay continuation checkpoint: 3,312/4,137 partitions, 303,409,428 archive rows, and 40,286/50,184 paired T-60/T-59 captures. The replay remains configured for 14 process workers. Its process tree used about 7.0 GiB RSS, with 17.4 GiB system RAM free at this checkpoint; a recent 10-second sample measured 13.4 logical-processor equivalents for replay. Concurrent Stage 5 work remains active and untouched; no replay scope or semantics changed.

- Replay was interrupted with Ctrl+C after the atomic checkpoint at 3,336/4,137 partitions (307,674,686 source rows; 40,574 paired T-60/T-59 captures; last partition 2026-09-03T14.parquet). During the run, free RAM fell to 4.1 GiB while the concurrent Stage 5 trader-cost process reached about 42.6 GiB RSS; Windows reported 95.8/99.6 GiB committed and active paging. The replay process tree exited and released its memory; free RAM recovered to 12.5 GiB. Stage 5 jobs were left untouched. Resume from this checkpoint after adequate headroom returns.

- A memory-bounded restart using a file-based Windows multiprocessing entry point and 8 workers verified the 3,336 checkpoint but was interrupted before processing more partitions: system commit reached 84.2/85.1 GiB with 7.9 GiB available and active paging. After the replay process tree exited, the checkpoint remained unchanged; available RAM recovered to 16.7 GiB and commit fell to 66.1/82.6 GiB. The Stage 5 trader-cost job remains active and untouched.

- The file-based 8-worker replay resumed from 3,336 and completed the next 12-partition checkpoint at 3,348/4,137 (309,214,335 source rows; 40,717 paired captures; last partition 2026-09-04T02.parquet) in 152.3 seconds. It was interrupted at that atomic checkpoint when free RAM reached 7.5 GiB and commit reached 83.9/86.0 GiB with paging. After its workers exited, free RAM recovered to 10.5 GiB and commit to 69.5/87.4 GiB; the Stage 5 trader-cost process remained active at about 44.3 GiB RSS. Stage 5 jobs were left untouched.

- Replay wznowiony 2026-10-11 19:19:03 +02:00 po dostępie do pamięci; od checkpointu 3,348 uruchomiono 20 workerów na 20 logicznych procesorach (14 rdzeni fizycznych). Od tego momentu osiągnięto 3,468/4,137 partycji (328,526,250 wierszy źródłowych; 42,157 sparowanych przechwyceń T-60/T-59). Dwa ostatnie bloki 12 partycji przy 20 workerach zajęły po około 100–120 s; próbka obciążenia wyniosła 18.4 logicznego procesora. Wolne RAM utrzymywało się w okolicy 47 GiB, bez stronicowania. Wcześniejszy, niewyjaśniony BrokenProcessPool przy 3,120 nie powtórzył się w bieżącym odcinku; zakres i semantyka replayu pozostały bez zmian.

- Kontynuacja replayu na 2026-10-11 20:32 Europe/Warsaw osiągnęła checkpoint 3,768/4,137 (411,187,581 wierszy źródłowych; 45,757 sparowanych przechwyceń T-60/T-59). Od poprzedniego odnotowanego punktu 3,468 przybyło 300 partycji; początkowe 24 partie dokończono przy 14 workerach, dalsze przy 20 workerach na 20 logicznych procesorach (14 rdzeni fizycznych). Próbki CPU podczas replayu wynosiły 18.2–19.2 logicznego procesora. Bloki 12 partycji trwały zależnie od liczby wierszy około 109–338 s; przepustowość w dużych blokach pozostawała w pobliżu 18–19 tys. wierszy/s. Wolna pamięć utrzymywała się w przybliżeniu w zakresie 42–48 GiB, bez utrzymującego się stronicowania. Bieżący odcinek nie powtórzył wcześniejszego BrokenProcessPool; zakres i semantyka eksperymentu pozostały bez zmian.

- Kontynuacja replayu na 2026-10-11 21:12:51 +02:00 osiągnęła checkpoint 3,900/4,137 (453,865,975 wierszy źródłowych; 47,341 sparowanych przechwyceń T-60/T-59). Od checkpointu 3,768 przybyło 132 partycje; replay działa przy 20 workerach na 20 logicznych procesorach. Próbki obciążenia wynosiły około 14–19 logicznych rdzeni zależnie od shardów. Wolna RAM utrzymywała się w zakresie 39–42 GiB, bez stronicowania. Pozostało 237 partycji; zakres replayu bez zmian.

## Fee and order-minimum correction checkpoint (2026-10-12)

- Continued from commit 3c90264962a5fde20505ecf6e13d2b7827ef3348. Reused and hash-verified the completed development OOF predictions, evaluated-holdout predictions, and T-60/T-59 snapshots for all 50,184 markets. No training, model refit, broad book replay, paid compute, hosted inference, market-data service, or live order was run.
- Corrected historical entry fees through the shared date-assigned BTC5m fee rules: 7.2% before 2026-05-06 00:00 UTC and 7.0% from then; V1 share collection, the estimated exchange maintenance pause, and V2 cash collection are applied by execution time. Snapshot fee values remain audit-only. The rule lookup now caches immutable rules without changing fee arithmetic.
- Corrected Gamma orderMinSize handling to USDC and compare it with the requested FAK BUY amount. The current Gamma minimum is not treated as historical metadata; the fallback is 5 USDC. Partial fills remain eligible after the requested order passes the minimum and fees are applied only to filled size.
- Development selection chose no-trade at USD 100.00. The best active challenger finished at USD 99.408 after 2 trades; the zero-hurdle free-cash policy is also the required uncapped 5% control. The fixed-5 control is reported separately and is not a selectable hurdle-grid candidate.
- Historically exposed holdout results: selected no-trade USD 100.00, 0 trades; active challenger / 5% control USD 99.40031, 2 trades, USD 0.35844 fees, 5.175% max drawdown; fixed-5 control USD 1.17858, 566 trades, USD 100.37152 fees, 99.009% max drawdown. Accounting audits passed for both active controls. All seven slippage points were fully re-simulated with separate USD 100 balances.
- The correction report is [btc_preopen_research_fee_correction_20261012.md](../reports/btc_preopen/btc_preopen_research_fee_correction_20261012.md). The prior report remains in place with a superseded notice. Machine-readable outputs are isolated under `data/analysis/polymarket/BTC/preopen_research_20261012_fee_correction/`.
- Regressions passed: 24 economic-replay tests, 32 T-59 reassessment tests, 11 fee-rule tests, and 6 research tests. The correction took 565.4 seconds; sampled peak process working set was about 5.9 GiB. The correction is committed as `1b01c9f` and included in `origin/main`.

## Frozen signal diagnostic checkpoint (2026-10-12)

- Continued from commit `1b01c9ff2b5f4ba44ef6facb1a70e44d82a0000b`. Reused and re-verified the frozen OOF manifest, evaluated holdout predictions, model bundle, and T-60/T-59 snapshot hashes. The diagnostic used no training, model refit, broad book replay, or live configuration changes.
- Evaluated 80,352 predictions, 79,680 confirmed markets, 79,666 official outcomes, and 50,184 paired T-60/T-59 snapshots. Development ends before 2026-07-01 UTC; holdout covers 2026-07-01 through the exclusive 2026-10-07 cutoff. Independent $5 entries choose a side at T-60 and execute the same side at T-59, with no shared balance. All five frozen EV hurdles were reported.
- Holdout official-outcome quality is weak: calibrated AUC 0.5220, log loss 0.69247 versus 0.69315 for the 0.5 baseline, and Brier 0.24966 versus 0.25000. Frozen development calibration bins were applied to holdout. The official development selector remains `no_trade`; the 0% EV active challenger is diagnostic only.
- At zero hurdle, 6,248 holdout fills generated USD 618.58 gross PnL and USD -495.43 net PnL on USD 31,240 turnover. Net PnL/turnover block-bootstrap mean was -1.48% (95% CI -4.36% to 1.68%); expected minus realized net PnL averaged USD 0.294 per fill (95% CI USD 0.121 to USD 0.458). The report separately reconciles T-60/T-59 valuation, payout residual, and realized fee effect. All holdout EV hurdles lost after fees.
- Diagnostic 5%-free-cash portfolios started independently at USD 100/500/1,000 and ended at USD 99.40/97.20/96.91 after 2/582/603 trades. Current Gamma order minimum metadata is not historical; with the accepted USD 5 fallback, minimum skips numbered 23,105/20,869/20,773. The USD 500 and USD 1,000 runs had no fills after their first minimum skip; these diagnostics do not change the selected no-trade policy.
- The report and four small SVG figures are in [btc_preopen_signal_diagnostic_20261012.md](../reports/btc_preopen/btc_preopen_signal_diagnostic_20261012.md) and `reports/btc_preopen/signal_diagnostic_20261012/`. Machine-readable ledgers and manifest are isolated under `data/analysis/polymarket/BTC/preopen_research_20261012_signal_diagnostic/`.
- The full diagnostic completed in 142.3 seconds. Five new diagnostic tests, 24 economic-replay tests, 32 T-59 reassessment tests, 6 research tests, 11 contract tests, and 11 fee-rule tests passed (89 total). Python compilation and `git diff --check` pass.

## T-59 independent diagnostic correction and BTC-market probability checkpoint (2026-10-12)

- Fixed `run_btc_preopen_signal_diagnostic.py`: the second return value from `_market_statuses(calendar, t59, t60)` was the T-60 decision valuation, not a T-59 execution valuation. Independent signal execution now prices both sides from actual T-59 snapshots while preserving the T-60 chosen side and requested amount. Added a regression where T-59 ask and depth change and the frozen T-60 side becomes unpriceable; the test verifies no side reselection.
- Scope audit found the separate 5%-free-cash portfolios already used the T-60 decision snapshots and actual T-59 execution snapshots. They were verified and reused; no portfolio replay or ledger rebuild ran. Recomputed only dependent independent-signal fills, aggregates, bootstrap intervals, and figures. The original signal report now links to its correction.
- Corrected zero-hurdle holdout independent signals: fills 6,248 -> 5,871; net PnL USD -495.43 -> USD -557.30; total expected-net-EV minus realized-net-PnL gap USD 1,862.93 -> USD 1,839.43; gap per fill USD 0.298 -> USD 0.313. The separate portfolio diagnostics are unchanged.
- Frozen BTC-market experiment used the existing causal BTC OOF/evaluated predictions and T-60/T-59 snapshots. It covered 10,795/47,483 (22.7%) eligible development markets and 24,736/28,221 (87.7%) holdout markets with valid two-sided T-60 quotes. No ask-age filter or price imputation was applied. C/D regularization used two chronological development folds (May and June); the April fold was excluded from parameter selection because it had no prior book-labelled training sample. Holdout had already been viewed and remains diagnostic.
- On the identical holdout sample, the market reference had log loss 0.69158 and Brier 0.24923 versus calibrated BTC's 0.69245 and 0.24965; BTC had higher AUC (0.5227 vs 0.5202). Adding BTC to market (D vs C) raised AUC by 0.0087 (paired three-day-block 95% CI 0.0044 to 0.0144), but did not improve log loss (+0.00005, CI -0.00062 to 0.00060) or Brier (+0.00002, CI -0.00031 to 0.00029). Only two coefficient folds were available.
- At zero EV hurdle, D reduced expected-minus-realized PnL gap per fill to USD 0.239 from USD 0.313 for A, but realized net PnL remained negative: USD -635 for D versus USD -557 for A. D's monthly realized PnL was USD -553, +114, +109, -306 (July through October); the improvement did not persist every month. Market reference produced no positive post-fee ask-EV signals. Development-only portfolio selection chose market-logistic C at 0% EV; the historically viewed holdout then lost USD 4.33 / 400.96 / 904.70 from separate USD 100 / 500 / 1,000 starting balances.
- No main BTC training, broad archive replay, or live execution ran. The reports are [the corrected signal diagnostic](../reports/btc_preopen/btc_preopen_signal_diagnostic_correction_20261012.md) and [the BTC-market probability experiment](../reports/btc_preopen/btc_market_probability_experiment_20261012.md); frozen rules and development-only selection are versioned beside them. Machine-readable experiment outputs remain in the ignored local `data/analysis/polymarket/BTC/btc_market_probability_experiment_20261012/` directory. Validation passed: Python compilation; 6 signal-diagnostic, 32 T-59 reassessment, 24 economic-replay, and 6 research tests (68 total); `git diff --check`.


## Nested BTC-market probability correction experiment (2026-10-12)

- Continued from `8de9135`. This is a new model and policy selection experiment, not an accounting correction. It reuses the hash-verified OOF/evaluated predictions and corrected T-60/T-59 snapshots. Configuration SHA-256: `3c07cb2d2e9efbd8eb6881c5750e027055ec7124d1f05498e9f711055de75bd4`; frozen pre-July selection SHA-256: `8fd1a2d3adffeb25575f259d4269d106093e0c14b16b0fa1d871e07404bf13cd`.
- Added controls B/C/D and two fixed families: E is a probability mixture with `w=[0, 0.1, 0.25, 0.5, 1]`; F is a market-logit offset with L2 penalties `lambda=[0.1, 1, 10]`. Both include exact no-correction controls. The single BTC input is the existing calibrated probability. Selection used only data before 2026-07-01. Outer May/June validation used earlier-prefix inner time folds and purged labels unavailable at each validation boundary. Common OOF evaluation contains 8,676 markets; 24,736 July-October markets are historical diagnostics because that holdout had already been viewed.
- The market reference B had nested OOF log loss 0.69299, Brier 0.24992, and ECE 0.0135. A had better log loss (0.69231); B beat C on log loss by 0.00080 (paired 3-day block 95% CI 0.00018 to 0.00153), while D's point log loss was 0.00012 below B (CI -0.00119 to 0.00102). Mixture E had log loss 0.69242 and Brier 0.24963; versus B, delta log loss was -0.00057 (CI -0.00124 to 0.00013), and versus D, -0.00045 (CI -0.00106 to 0.00018). These intervals include zero. Final pre-holdout choices were E `w=1` (BTC-only A) and F exact no-correction (market B), providing no evidence for a useful small BTC correction.
- On fixed-$5 development orders using T-60 side selection, actual T-59 execution, fees, and the existing EV hurdle grid, the declared gates selected BTC-only A at a 1% hurdle: 1,035 fills over 43 days, net PnL $264.52, 3-day block CI $37.74 to $537.86, with May and June fold PnL both positive. This interval is conditional on the chosen candidate and is not multiplicity-adjusted. E at 1% made 462 fills and $102.16, but its CI (-$53.48 to $286.62) includes zero. The no-trade control remains explicit.
- The separate 5%-of-free-cash holdout feasibility account started at $100, made 2 fills, and lost $0.60 after minimum-size skips; stake was not boosted. Same-execution A and D comparisons keep fills, prices, fees, and payouts fixed while rescoring probabilities. E was better on D's chosen basket but worse on A's; block intervals were wide and included zero. July-October probability, own-selection economics, and monthly results are diagnostic only.
- Report: [btc_market_probability_nested_20261012.md](../reports/btc_preopen/btc_market_probability_nested_20261012.md). Frozen configuration, selected parameters, detailed outputs, summary CSVs, and execution ledgers are saved alongside the report or in ignored `data/analysis/polymarket/BTC/btc_market_probability_nested_20261012/`. The completed computation took 178.1 seconds. No main BTC model training/refit, book replay, or live configuration change occurred.
- Validation: the 5 new focused experiment tests passed; both Python files compiled; the configuration and frozen-selection JSON parsed successfully. `git diff --check` is recorded after final staging.

## BTC model update experiment (2026-10-12, pre-training checkpoint)

- The next authorized step is a bounded main-model comparison, not another probability blend: frozen A, a reoptimized current pipeline, and the same pipeline with six causal price/volume candidates absent from A's selected 48 features. The frozen pre-registration is `configs/research/btc_preopen_model_update_20261012.json`; total budget is 100 requested model trials across two variants and five outer folds (10 per variant/fold, minimum 5 successful). The existing feature-generator and selector budgets are preserved and shared within each fold.
- Target audit found no target correction to make: for a market opening at `Opened+2m`, the Binance COIN-M BTCUSD index proxy compares `Open[Opened+2m]` with `Close[Opened+6m]`; all five market candles are required, the tie resolves UP, and the label becomes available at `Opened+7m`. The model decides at `Opened+1m` (T-60), with execution at T-59. Price-history labels are built independently of Polymarket quote coverage; official settlement remains a separate evaluation target. This proxy is not Chainlink settlement.
- The frozen A bundle and corrected T-60/T-59 snapshots were hash-verified. Reused snapshot coverage is 50,184 markets at each time; no event replay is part of this run. The saved pre-run economics contain the earlier fixed-$5 A/EV 1% holdout result and the new runner will require an exact recomputation match before reporting it.
- Baseline A audit: 3,327,267 generated dataset rows before fit filters, 3,186,140 model fit rows, 637,228 decision rows, 91 selector candidates scored, 15 top-k checks, 48 selected features, and best iteration 34. Its holdout tuner requested 40 trials and completed 18 successfully. The final report will also include fold-specific sample/feature/trial counts, calibration periods, proxy-versus-official target agreement, no-trade counts, fixed-$5 economics, and separate $100/$500/$1,000 feasibility portfolios.
- Workload counters: the price input is 3.32 million one-minute rows; the existing complete chronological procedure has five outer folds (calibration seed, April, May, June, July–October). New holdout results are historical diagnostics because this period was viewed in earlier research; model and policy choice are frozen from pre-July development OOF only. Live remains off, and no deployment refit is included.
- Runtime estimate uses measured source-run manifests at the same data scale: the five earlier pipeline runs took 38,464 aggregate stage-seconds (10.7 h) with up to 40 tuning trials per fold. The new run adds one separate model search per fold, reuses the fold's unchanged generator/selector stages across its two feature variants, and requests 10 trials per candidate. Planning estimate is 10–13 h for the complete two-variant training/evaluation path, followed by a short report/portfolio stage. This is an estimate from completed source runs, not a smoke-run extrapolation.
- Resource check at 2026-10-12 22:49 Europe/Warsaw: i7-13650HX (14 cores/20 threads), RTX 4060 Laptop (8 GiB; 6.8 GiB free), 63.7 GiB system RAM with 20.9 GiB free. Two unrelated user Python processes were active with working sets 18.5 GiB and 13.3 GiB. They were left untouched; do not start the memory-heavy training until those processes finish and resources are rechecked.
- Pre-run validation: model-update tests 7/7, walk-forward tests 7/7, target-contract tests 11/11, nested probability tests 6/6, candle feature tests 4/4, and signal-diagnostic tests 6/6 passed (41 focused tests). Added checks for fold/join target availability, proxy-label agreement, no-trade counts, and future-candle perturbation. Modified Python files compile and `git diff --check` passes. The feature-causality test emits an existing Pandas 4 deprecation warning from `features/candle_features.py`; no unrelated cleanup was made.
- Pre-registration code/config/tests were committed as `a4eb863` and pushed to `origin/main` before model training. Follow-up resource check at 2026-10-12 23:02 Europe/Warsaw: the existing feature-generation process was at 27.1 GiB working set and a concurrent decomposition process at 11.7 GiB, leaving 15.6 GiB system RAM free. Both were left untouched; the model update has not started.
- Follow-up at 2026-10-12 23:15 Europe/Warsaw: the user-owned `--exit E60` process completed and the same feature-generation workflow started `--exit E120`. RAM recovered to 52.7 GiB free at the new process start (0.1 GiB working set); do not assume that is its peak, as earlier phases grew above 42 GiB. Keep the BTC model run deferred until this phase completes or its memory use stabilizes with sufficient headroom.
- Resource update at 2026-10-12 23:38 Europe/Warsaw: `--exit E120` remains active; sampled peak working set rose from 15.9 to 27.3 GiB, while available RAM fell to 29.6 GiB. Its working set is still increasing. No BTC training has started; do not interrupt the user-owned process.
- Resource update at 2026-10-12 23:55 Europe/Warsaw: `--exit E120` remains active at 32.1 GiB working set / 36.4 GiB peak, with 21.5 GiB free. This is still rising toward the previously observed 42+ GiB range. No BTC model training or book replay has started.
- Resource/input checkpoint at 2026-10-13 00:00 Europe/Warsaw: `--exit E120` completed and a new user-owned `--exit E300` feature phase started (0.1 GiB at first sample); system RAM was 53.5 GiB free and the RTX 4060 had 6.3 GiB free at 14% utilization. Frozen-input verification passed again: source research/walk-forward/holdout manifests completed, 50,184 corrected T-60 and T-59 snapshots each, A bundle SHA matched, and A counts remained 3,327,267 generated rows / 3,186,140 fit rows / 637,228 decision rows. Wait for the new phase's peak before training; no BTC model training or replay has started.
- Final pre-training checkpoint at 2026-10-13 01:14 Europe/Warsaw: the user-owned `--exit E300` process completed, with observed peak 33.9 GiB working set / 35.8 GiB private memory and a 19.3 GiB low-water mark for free system RAM. Its parent then ran feature assembly, trader-cost model/replay phases, and a no-go diagnosis; their observed peaks were lower (about 17.7 GiB private for trader-cost replay and 14.1 GiB for no-go diagnosis). No Python workload remains; only low-resource process monitors are waiting. System RAM is 63.7 GiB total / 53.4 GiB free; D: has 262.7 GiB free. GPU engine counters show 8.2% 3D use by the user's game and 2.0% video decode; training will use the frozen 20-thread configuration. The frozen source manifests, A bundle, corrected snapshots, and complete 41-test preflight were already verified; the runner will repeat frozen-config and source checks before training. BTC model training still has not started at this checkpoint.
- Training checkpoint at 2026-10-13 01:41 Europe/Warsaw: `run_btc_preopen_model_update.py` started after the frozen-config and source/hash preflight passed (50,184 T-60 and T-59 snapshots; baseline A bundle SHA matched). In the calibration-seed fold, indicators completed in 445.7 s; reaction-profile search completed 24 trials (1 pruned) in 500.2 s; volume-profile search completed 24 trials in 382.9 s. The best inner-fold generator scores were 0.692986 (reaction) and 0.692881 (volume); these are generator tuning objectives, not model-selection results.
- The full feature dataset stage was interrupted with Ctrl+C before any target-weight, selector, or model trials started. A separate user-owned `scripts/stage5_v2_low_impact.py --phase windows --workers 4` job had become active and total free RAM fell to 4.7 GiB while our feature builder held about 21.8 GiB private memory. Our runner was stopped to preserve memory headroom; the user's process was left untouched. After interruption, free RAM recovered to 32.9 GiB while the user process and its four workers remained active. The experiment's inner manifest still marks `final_feature_dataset` as running; the same frozen run root can resume and rerun that incomplete stage, while the three completed generator stages remain hash-checkpointed. A 2,329,720,393-byte partial atomic-write temporary parquet named `.BTCUSD_INDEXVOL_UM_BTCUSDT1m_research_cutoff_20261007_preopen_v1.28244.tmp.parquet` remains in the ignored run directory; its removal was rejected by automatic review, so it was left in place. No trials, history, folds, or precision were reduced. Resume only after the user-owned four-worker job ends and a fresh resource check confirms safe headroom.
- Resume checkpoint at 2026-10-13 02:15 Europe/Warsaw: after the four-worker job completed, the same runner resumed in the calibration-seed fold. Hash checks skipped the completed indicators, reaction-profile, and volume-profile stages; `final_feature_dataset` completed in 226.5 s with 3,327,267 rows (1,667,962 UP, 1,659,299 DOWN, 6 missing labels). The target-weight stage then ran for about 25 minutes and wrote `candidate_metrics.parquet` and `candidate_fold_metrics.parquet` through 02:14:12. A new user-owned `scripts/stage5_v2_market_interaction.py --phase features --workers 2` job started; free RAM dropped to 6.7 GiB while our runner held 44.3 GiB private memory. Our runner alone was interrupted, and free RAM recovered to 37.3 GiB while the user's two workers remained active. The inner manifest leaves `target_weights` as running. `optimize_target_weights.run_proxy_weight_search_for_subset` loads its existing candidate and fold-metric checkpoint files on resume, so the completed target-weight candidates remain reusable; the frozen 16-candidate search is unchanged. Do not resume until that user job ends and resources are rechecked.
- Second resume/pause checkpoint at 2026-10-13 02:21 Europe/Warsaw: the two-worker feature phase had ended and the user-owned `scripts/stage5_v2_market_interaction.py --phase models` was active. The BTC runner resumed from its verified completed stages and reloaded the target-weight stage; free system RAM fell to 6.3 GiB while its private memory reached 50.1 GiB, with the user process using 7.3 GiB private. After 15 seconds free RAM remained near 6 GiB, so only the BTC runner was interrupted. It exited and released memory; the user process was left untouched and a later sample showed 49.6 GiB free. The target-weight candidate checkpoint files remain in the same run root. Resume after the user-owned model phase completes and a fresh resource check confirms sufficient headroom.
- Memory-pressure checkpoint at 2026-10-13 03:02 Europe/Warsaw: after the user-owned market-interaction `report` process finished, the calibration-seed `A_reoptimized` pipeline resumed. Its frozen 16-point target-weight search completed in 874.5 s over 2,793,020 fit rows and 558,604 decision rows, with the candidate and fold-metric files verified in the stage manifest. `feature_selection` then started, but process private memory reached 58.4 GiB and available system RAM fell to 2.3 GiB. The BTC runner alone was interrupted; after exit, 56.3 GiB was free. The feature-selection stage had not written final artifacts and must rerun.
- Bounded-memory implementation committed and pushed as `78bbf11`: after the development-row feature slice is made, the pipeline now releases the full 656-column feature frame and redundant contract frame before target-weight search and feature selection. After fold-local feature selection, it reloads only the selected feature columns from the same Parquet source in the same order; existing NaN/Inf handling and float64 storage are preserved before the existing float32 model conversion. No data, features, folds, candidate counts, seeds, or model settings changed. The selected-column reload equivalence test passes; the focused model-update suite passes 8/8, and Python compilation plus `git diff --check` pass.
- This implementation changed the pipeline code hash, which participates in stage and source identities. Existing completed stage artifacts remain preserved locally; resume uses the new identities and will recompute any stage that cannot be verified under the updated code fingerprint. The local experiment manifest now records pipeline SHA-256 `8c4ae7ffa64cb134e342383d7f5c8873084929235797e44b5b889630a1edf72a`; the frozen-config and source-identity preflight passed before the next run.
- Third resume/pause checkpoint at 2026-10-13 03:13 Europe/Warsaw: resumed under the new pipeline hash after confirming no Python workload and 54 GiB free. The new indicator stage signature began a full fit; five of six indicators (ADX, Bollinger Bands, Chaikin Oscillator, Keltner Channel, MACD) saved complete result files. Available RAM then fell to 1.7 GiB while a separate user-owned `scripts/stage5_v2_token_flow.py --phase rows --workers 3` process was active alongside its three workers. The BTC runner alone was interrupted. Its pool exited, the user's job remained untouched, and RAM recovered to 38.4 GiB (later 35 GiB while that job continued). `fit_indicators.main` verifies each saved result's configuration hash and minimum completed generations before skipping it, so those five completed indicator results remain reusable; the sixth fit must finish on resume. Wait for the token-flow job to finish and recheck resources before restarting.
- Resume checkpoint at 2026-10-13 03:23 Europe/Warsaw: after a fresh resource check (52.7 GiB free), the updated-hash runner resumed in the calibration-seed fold. It reused the five validated indicators and completed StochOsc; the indicator stage took 72.6 s. The fresh reaction-profile search completed its full 24-trial budget in 467.2 s (23 complete, 1 pruned). The fresh volume-profile search then started with its full 24-trial budget; its SQLite study is being checkpointed. A concurrent user-owned token-flow replay overlapped briefly and was left untouched; it has since exited. The runner uses 4.7 GiB private memory with 52.7 GiB free at this checkpoint. The inner manifest still shows `feature_selection` as running from the interrupted pre-optimization attempt; no final selection artifacts were written then, and this state will be replaced when the updated-signature selection stage is reached.
- Model-update resume checkpoint at 2026-10-13 05:11 Europe/Warsaw: calibration-seed `A_reoptimized` completed with 5/15 successful trials; `B_dynamic_price_volume` initially stopped at 4/15 because the implementation allowed only five retries after ten requested trials. The frozen procedure requires ten requested and at least five successful trials, with a 2,700 s model-tuning/fit budget (2,430 s tuning allowance); it does not cap retries at 15. Added a standalone continuation script that leaves the fingerprinted training source and all completed generator/selector artifacts unchanged, validates the frozen input/config hashes and failed stage signature, then resumes the same Optuna SQLite study with the same objective, seed, sampler, pruner, and search space for at most the remaining tuning allowance. The failed B attempt used 421.6 s; one additional trial completed, giving 5/16 successful and a best objective of 0.692252 (trial 6). Tuning continuation took 68.9 s; final fit took 2.7 s. B produced a 68-feature bundle, and fresh raw-prefix verification passed with zero feature mismatches and zero raw/calibrated probability delta (68 features compared; 203.3 s). The standalone B pipeline completed in 311.3 s. The executed continuation helper SHA-256 recorded in the stage result is `213371b5c2dcef1ccf29739fe94ff6f68563e1df5664cea98c72c472b6987d60`; the committed helper adds a pre-resume checkpoint consistency guard and has SHA-256 `e18092f97c64ea5bae7f3d6f79d020354dee00419a9af721bf76d239f2cdfec1`. The core training source remains `8c4ae7ffa64cb134e342383d7f5c8873084929235797e44b5b889630a1edf72a`, and frozen experiment config SHA-256 remains `15d7ca80ba138e6862c2b96357f4265a3910022c9cf20994237dee94983fc1d1`. Two focused `unittest` regressions pass, as do Python compilation and `git diff --check`. The user-owned Stage 5 acquisition process remains untouched. Next: resume the outer model-update runner to materialize B OOF and continue the remaining folds; holdout has not been used for selection.
- Outer-run checkpoint at 2026-10-13 12:20 Europe/Warsaw: resumed the standard runner, hash-skipped completed calibration-seed A/B pipelines, and materialized B's 30,157 OOF rows (68 features). `dev_2026q2_a` then reached the frozen 21,600 s indicator-stage runtime limit before all six indicator configurations were fitted. The stage had hash-valid saved results for ADX (8 generations) and Bollinger Bands (2 generations; the code's frozen minimum is one); it stopped before Chaikin Oscillator, Keltner Channel, MACD, and StochOsc, so no incomplete stage was accepted. This was a stage timeout, not memory exhaustion: free RAM recovered to about 53 GiB, and the concurrent user-owned Stage 5 acquisition job was left untouched. Resume the same fold/run root; the two valid fit results are retained and the remaining configurations will use the same eight-generation budget and fresh per-attempt stage deadline. No holdout outcomes entered selection.

## BTC model-update continuation checkpoint - 2026-10-13 21:38 (Europe/Warsaw)

- The frozen experiment configuration remains SHA-256 `15d7ca80ba138e6862c2b96357f4265a3910022c9cf20994237dee94983fc1d1`; the training pipeline remains `8c4ae7ffa64cb134e342383d7f5c8873084929235797e44b5b889630a1edf72a`. No preregistered setting or training source was changed.
- Development fold `dev_2026q2_c` completed for both candidates (8,640 OOF rows each). Resuming the same tuning studies within their remaining frozen budgets brought A and B to the required five successful trials; best objectives were 0.69225813 and 0.69227078. Feature selection recommended 64 features; the minimum-savings gate was not met. The development freeze used 10,795 common rows and selected `A_frozen`; holdout was excluded from selection.
- The outer updater exposed two existing runtime defects: its calendar input lacked `nominal_decision_at`, and its freeze serializer looked up the already-present rule under an incorrect nested key. Resume-only in-memory shims derived decision time as market start minus one minute (validated against all six completed development OOF files) and supplied the existing rule under the serializer's expected key. The original config and model code stayed unchanged; the run manifest records both patches and their source identities.
- Holdout `A_reoptimized` completed: 3,186,140 fit rows, 64 features, 28,224 predictions, and 6,983.9 s pipeline time. This period is historically exposed and these results are diagnostic. On the complete price-proxy labels, Platt output had AUC 0.52107 and Brier 0.249661 (n=28,224); against the available official labels it had AUC 0.52187 and Brier 0.249660 (n=28,221). Economic replay was not estimable without pre-start quotes.
- Holdout B tuning resumed from its existing checkpoint without changing the study or budget, but reached the frozen time limit at 4/5 required successful trials (77 total: 4 complete, 73 pruned). Its model-tuning stage is recorded failed; B produced no final model or holdout evaluation. The outer model-update manifest therefore remains `development_selection_frozen`, with no completed A/B holdout comparison. Do not extend the budget or lower the success minimum under this preregistration.
- Five small run-specific resume helpers used in this continuation are kept under `scripts/` for provenance and audit. At that checkpoint, no raw data, model binaries, or experiment-stage outputs were added to Git.

## BTC model-update partial report checkpoint - 2026-10-13

- Built `reports/btc_preopen/btc_preopen_model_update_20261012_partial.md` with `python build_btc_preopen_model_update_report.py`. The report uses hash-verified local predictions, model artifacts, and corrected T-60/T-59 snapshots; it did not run training, a model refit, or an event replay. Status is `partial_report_completed_b_incomplete` because B has no final model or holdout predictions.
- Development selection used the frozen common sample of 10,795 official outcomes. `A_frozen` remains selected under the preregistered gate. The paired development mean log-loss deltas versus A_frozen were -0.0003383 for A_reoptimized (Bonferroni-adjusted 97.5% interval [-0.0009446, 0.0001875]) and -0.0001211 for B ([-0.0005666, 0.0003326]). Both challenger point estimates were lower, but neither upper bound cleared zero; this does not show that all new models have worse mean metrics.
- Holdout probability quality is reported separately for official outcomes (28,221 rows) and the Binance proxy (28,224 rows). The descriptive A_reoptimized-minus-A_frozen delta log loss was +0.000001 on official labels (95% 3-day block interval [-0.0002244, 0.0002372]) and -0.000051 on proxy labels ([-0.0002747, 0.0001606]). The period was historically exposed. The fold feature selector had zero savings versus its best k in all three folds, below the required 20; B added 5, 5, and 6 candidate features.
- The training evaluator does not check quote coverage. The separate economic report used the verified corrected snapshots (50,184 markets at each horizon); the earlier checkpoint phrase “not estimable without pre-start quotes” described the prediction evaluator, not absence of quotes. At the fixed USD 5 policy, A_frozen had 4,272 signals and 4,018 fills. Mean forecast chosen-side P(win) was 52.64%, versus 48.56% realized. Expected net EV was USD 1,269.08 at T-60 and USD 1,242.33 at T-59 (change -USD 26.75); realized net PnL was -USD 732.16. The expected-minus-realized gap was USD 1,974.49, with a 95% moving-block interval of USD 0.274 to 0.680 per fill. These historical selected-fill results support a forecast/outcome gap; they do not identify one cause. A_reoptimized produced 2,521 fills, expected net USD 1,033.96 at T-59, and realized net PnL -USD 294.72.
- A_frozen's recomputed fixed-order result exactly matches the previous market-level ledger: 4,272 qualified signals, no missing or additional condition IDs, and zero changed ledger fields. All 4,018 fills used full book depth; no proxy fills were used. The funnel and exclusion counts are in the report tables.
- B's final tuning study contains 4 COMPLETE, 73 PRUNED, and 0 FAIL trials (77 total), short of the frozen 5-success minimum. The first attempt used about 496.9 seconds; the resumed tuning stage used 1,938.816 seconds, for about 2,435.7 seconds cumulative against the 2,430-second tuning allowance. The roughly 5.7-second overrun is within logged setup/cleanup and timestamp-rounding uncertainty; the final fit was not reached. Four completed trials reached their best iteration after the first pruning checkpoint at iteration 25, but pruned trials' counterfactual curves are unknown, so harmful pruning is not established.
- Recommended diagnostic, not run: evaluate five fixed already-pruned parameter sets across the three existing development folds, with no TPE suggestions or selector/generator reruns. Observed development trial durations estimate about 9.7 minutes of model trials; reserve 15 minutes including overhead. The five configurations and selection rule are in `b_pruned_configs_for_development_test.csv`.
- Resume/evaluation fixes now preserve per-stage attempt provenance and cumulative tuning time, treat an unmeasured interrupted attempt as exhausted budget, derive and validate `nominal_decision_at = market_start_utc - 1 minute`, and require exact reuse of the frozen selection rule. The prediction evaluator now says quote coverage was not checked instead of asserting economic infeasibility.
- Rebuild the partial report with `python build_btc_preopen_model_update_report.py`; report tables are under `reports/btc_preopen/btc_preopen_model_update_20261012_partial/`. Live trading remains off. No deployment refit, order, or policy change was made.

## BTC model-update audit continuation - 2026-10-14

- Fixed the durable tuning continuation to stop only when both the requested trial count and minimum successful count are reached. The result and history now distinguish target completion, minimum success, and budget exhaustion; attempt history accumulates every new trial number. The model-update runner's timeout acceptance gate remains unchanged: it requires five successful trials before final fit and marks a result incomplete when the requested ten-trial target was not reached. Final-fit B ended at 4/5, so it remains rejected and has no final model or holdout score.
- Fixed `_development_freeze` to serialize the existing selection-rule mapping in the same shape as the historical freeze. Its regression exercises real payload creation, reuse, changed rule, and changed input identity.
- Rebuilt the partial report from existing predictions, snapshots, and saved ledgers. Fixed-$5 independent-order net PnL / turnover is -3.6444% for A_frozen and -2.3381% for A_reoptimized. The USD 100 portfolios recorded 23,104 / 23,107 minimum-order skips, zero locked-cash skips, and 1,630 / 1,628 other skips. Every minimum skip requested 5% of free cash and was below the accepted USD 5 fallback. Final free cash/equity/stake were USD 99.400310 / 99.400310 / 4.970016 and USD 94.825000 / 94.825000 / 4.741250; last trade entries were 2026-07-01 04:39:01Z and 04:19:01Z. Other skip reasons are itemized in the report. Historical Gamma minimum metadata remains unavailable; the small losses do not demonstrate strategy robustness.
- Ran the separate fixed-parameter pruning continuation diagnostic: five PRUNED source configurations x three development B folds, using fold-local B features, the saved ten purged CV splits and weights, unweighted decision-row log loss + 0.5 CV standard deviation, max 500 iterations, 50-round early stopping, and seed 20261004. All 15 runs completed in 1,052.2 seconds end-to-end (1,026.1 seconds in model trials). Full available metric curves and checkpoint values are in `reports/btc_preopen/b_pruner_development_diagnostic_20261014/`. Six runs found their best iteration after their source trial's prune checkpoint. Source trial 57 on development fold C/Q1 reached 0.692240 at iteration 73, beating that fold's best COMPLETE objective (0.692271) by 0.000031; the other 14 continuations did not beat their fold's best.
- An initial uncheckpointed development-A/Q1 attempt exposed that LightGBM's returned CV series can end at the best iteration while the pruning callback reports later checkpoints. The runner now captures every callback evaluation through early stopping; that pair was rerun and the final saved result matrix contains exactly 15 unique fold/configuration pairs. The reported 1,052.2-second runtime is for the successful complete run.
- The diagnostic does not replay historical MedianPruner decisions: its PRUNED source trials came from the separate final-fit B study, so it cannot estimate a false-prune rate or prove that a specific development decision was wrong. Recommendation: retain the frozen pruner for this experiment and run a controlled, same-study continuation/replay diagnostic before changing its warmup or rule. Model/policy selection remains A_frozen; holdout B, full pipeline training, feature generators, broad archive replay, deployment refit, and live trading were not run.
- Focused validation: 21 tuning-resume and model-update regression tests passed; all modified Python files compiled; `git diff --check` passed. Reproduce the small diagnostic without arguments with `python run_btc_preopen_pruner_development_diagnostic.py`; its completed-pair checkpoints are reused on resume.

## BTC vs market information-value checkpoint - 2026-10-14

- Closed the model-update and pruner decisions separately: development keeps `A_frozen`; `A_reoptimized` has no confirmed improvement under the frozen paired gate; `B_dynamic_price_volume` remains incomplete at 4/5 successful trials with no final model or holdout predictions; the completed fixed-configuration pruner diagnostic found no decisive evidence of harmful pruning. No deployment, deployment refit, or live orders are justified.
- Completed the frozen information-value analysis in [btc_information_value_20261014/report.md](../reports/btc_preopen/btc_information_value_20261014/report.md). No BTC training/refit, archive replay, holdout selection, or further pruner diagnostic was run. The run took 9.347 seconds.
- The primary `A_frozen` common quote sample contains 10,795 development markets across folds A/B/C. At similar market prices, BTC-minus-market buckets showed a higher UP rate in the upper middle bucket in A and in the highest bucket in C, but fold B was non-monotonic; this is descriptive and does not establish incremental value. The reused causal nested OOF C-vs-D comparison has 8,676 identical markets; pooled D−C ΔLL is −0.000923 (95% block CI [−0.001887, +0.000101]) and ΔBrier is −0.000462 ([−0.000943, +0.000049]). Both intervals include zero, so verdict: no demonstrated incremental information.
- The fixed EV1 ledger has 1,146 development signals / 1,133 fills with +$230.39 realized net PnL, compared with 4,272 historical holdout signals / 4,018 fills with −$732.16 realized net PnL against +$1,242.33 expected at T−59. Holdout remains descriptive; its gap is much larger than the −$26.75 T−60-to-T−59 repricing and does not identify a unique cause. All fills had full-book depth; no proxy fills occurred.
- Frozen protocol, input hashes, bins and uncertainty rules are recorded in `reports/btc_preopen/btc_information_value_20261014/analysis_manifest.json`; output CSVs and identities are alongside it. The manifest records that the historical model-update contract hash (`57d5f59…`) differs from the current clarified contract hash (`4de218f…`).
- Five focused `unittest` checks passed for causal prediction time, exclusion of T−59 fields from eligibility, duplicate-market rejection, and B/C sample nesting and outcome-independent selection. Reproduce the analysis without arguments with `python analyze_btc_market_information_value_20261014.py`. Live, deployment refit, and orders remain off. Recommendation: keep live off and collect a separately preregistered observation-only period before reconsidering; further tuning of this feature family has no strong current basis.

## BTC-plus-market prospective shadow test prepared — 2026-10-14

- Prepared the fixed prospective comparison `D_market_plus_BTC` vs raw `p_market` paired log loss; `D` vs existing market-only `C` is secondary and `A_frozen` is descriptive. The historical state is unchanged: no demonstrated incremental information is not proof of absence; `A_frozen` remains historically selected; `A_reoptimized` did not demonstrate improvement on official holdout labels; B remains incomplete and was not resumed; the historical holdout was exposed. The last conditional information analysis applied to `A_frozen`, not both A variants.
- Planning used the existing 8,676 common development OOF markets across 61 calendar days, including 16 empty dates; the historically exposed holdout did not inform model fit or power. With centered daily paired losses and 1/3/7-day circular blocks, the 90%-power primary MDE for 30/60/90 actual covered days ranges across block lengths from 0.001838–0.002288 / 0.001291–0.001668 / 0.001069–0.001354. At the fixed 240-calendar-day endpoint, estimated primary power is 91.6%/94.7%/98.7% for a 0.001 log-loss improvement, 40.0%/44.8%/61.9% for 0.0005, and 13.2%/15.2%/22.8% for 0.00025. Smaller effects require many months to multiple years under the uncertain planning regime. See [the full power and observation plan](../reports/btc_prospective_test_20261014/power_and_observation_plan.md).
- The protocol is frozen at `2026-10-14T03:26:18Z`, with a fixed 240 elapsed calendar days from the first scheduled prospective market, followed by 24 hours for outcomes only. Primary result: positive if the paired D-minus-raw 95% interval is wholly below zero; negative if wholly above zero; otherwise inconclusive. Failure of the registered coverage gates also means inconclusive. The test is not extended or replaced based on results. Protocol and exact source hashes are recorded in [the frozen config](../configs/research/btc_prospective_test_20261014.json) and [artifact manifest](../reports/btc_prospective_test_20261014/frozen_artifact_manifest.json).
- Added `run_btc_prospective_shadow.py`, a public-only append-only SQLite/WAL collector with frozen probabilities, T−60 and T−59 books, causal T−2-minute candle inputs, paired WebSocket candle ingestion, startup/gap REST reconciliation, measured feature/inference/request latencies, hypothetical policy/execution records, and later official outcomes. The shadow code has no order submission, cancellation, signing, or private-credential path. Run or resume from the repository root with `python run_btc_prospective_shadow.py`.
- The final-hash public smoke captured 3/3 consecutive markets (14:55, 15:00, 15:05 UTC). All forecasts were complete by T−59; both T−60 and T−59 books were valid; there were no REST fallbacks, capture errors, or WebSocket reconnects. T−60-to-prediction latency was 0.573/0.495/0.480 seconds; feature construction 0.114/0.014/0.014 seconds; inference 0.00057/0.00055/0.00041 seconds; WebSocket pair wait 0.0050/0.0106/0.0290 seconds. The three official targets were 1/0/0. The first two were received within the smoke's 10-minute outcome polling window; the third was retrieved by a read-only follow-up at 15:16:54 UTC after resolving at 15:11:25 UTC. The committed [smoke summary](../reports/btc_prospective_test_20261014/public_smoke_summary.json) records the measured cycle latencies and outcome extension; smoke data are excluded from the prospective sample.
- The test is prepared, not started; no prospective first-market time or evaluation date exists. Smoke forecasts and outcomes are development validation only. No BTC training, tuning, holdout fit, deployment refit, or trade ran.
- Validation: Python compilation passed; all 19 focused prospective shadow tests passed; `git diff --check` passed. The smoke exercised public data capture and official outcome attachment. Detailed protocol and operating notes are in [BTC_PROSPECTIVE_TEST_20261014.md](BTC_PROSPECTIVE_TEST_20261014.md); numerical power output is in [power_analysis.json](../reports/btc_prospective_test_20261014/power_analysis.json).

## BTC modeling audit continuation — 2026-10-15

- Audited the effective 2026-10-12 VP/RP and A/B model-update pipeline from its manifests and SQLite studies. Three development folds each ran 24 VP configurations (all completed) and 24 RP configurations (22 completed, 2 pruned); each study had no duplicate configurations. The spaces contain 20 VP and 12 RP dimensions, so this is limited search evidence, not saturation. The standalone profile scripts' 500-trial defaults were not the effective BTC runner budget. See [the full audit](BTC_MODELING_AUDIT_20261015.md) for stage budgets, trial times, objectives, data coverage, and model counts.
- Corrected the CV path so its per-iteration objective, stopping, pruning reports, best iteration, and final trial value use the same fold mean plus the existing standard-deviation penalty. Recency fold metrics are evaluated per LightGBM validation fold rather than by an extra prediction pass. Fixed a missing per-fold evaluator in the RP runner, covered by an actual small CPU CV test.
- Corrected pre-open readiness to the T-59 deadline (one second after nominal T-60), including the standalone `nightly_v1` profile's default budget (45 s → 1 s). A deterministic 12:00 UTC market example confirms the `Open[12:00]` versus `Close[12:04]` proxy, 12:05 label availability, and tie-to-UP behavior. Batch event time remains distinct from exchange receive time; the old historical batches do not have receive timestamps.
- The five-config × three-fold pruning continuation remains the available pruning evidence: 15/15 completed in 1,052.2 s, one beat the same-fold COMPLETE best by 0.000031. Keep the pruner provisionally; this is not a false-prune estimate. Recorded generator helper best iterations were 1–23 under a 300-tree cap, and the new helper pilot found no cap hits under either 300 or 600 trees.
- The development-only helper pilot rescored three preselected VP and three RP configs across six fixed CPU helper settings (36 CV fits, 370.3 s, six threads, ten purged folds, 615,257 decision rows). Rank ordering was unchanged for the larger tree cap, lower LR, and stronger regularization. The higher-capacity helper changed the VP top two by only 0.0000018 objective; top-two overlap remained 1.0. No helper reached 35 iterations. Peak process working set was 2.42 GiB; the largest feature matrix was 215.9 MiB. Keep the current helper for screening; see the [pilot report](../reports/btc_preopen/btc_generator_helper_diagnostic_20261015.md).
- **Scope correction, 2026-10-16:** the four-family ablation above was stopped at `calibration_seed/base_plus_rp/feature_selection` and marked `interrupted_scope_change`; it did not complete any comparison. No process from that run remains active. The compatible indicators and old VP/RP parameter values are recorded as inputs to the single bounded VP+RP pipeline; old CV scores, partial selector output, and dependent datasets are not reused. See [current VP+RP tuning status](BTC_VP_RP_TUNING_20261016.md) and the [historical follow-up report](../reports/btc_preopen/btc_modeling_followup_20261015.md).
- Targeted validation passed: 50 tests across pre-open contract, CV objective, model-update, tuning-resume, and walk-forward suites; changed modules compile. The 10-fold, 60-round CPU microbenchmark measured 0.416 s for CV plus post-CV fold predictions and 0.414 s for per-fold metrics inside CV (−0.6%, within small-run timing noise).
- The 240-day prospective observation is **deferred and not started**. Its frozen 2026-10-14 protocol and collector remain intact; the 3-market smoke is excluded from any prospective sample. No deployment refit, live setting, or order ran during this continuation.

## Frozen BTC conditional market-offset execution diagnosis — 2026-10-18

- Completed a read-only audit of the frozen D model, saved development OOF and holdout predictions, official labels, and existing T-60/T-59 snapshots. All source hashes matched; 33,411 saved official labels matched the official market index, including the frozen release-time rule. The final 43-tree model reproduces holdout margins and probabilities exactly; development quality continues to use fold-specific saved OOF predictions.
- Reproduced the 24,736-row holdout portfolio funnel at fixed $5: 1,625 markets had no priceable T-60 side, 23,074 had no positive net EV, 37 had positive EV below 1%, and none met the 1% hurdle. Those 37 market/side intents exactly match the frozen portfolio decisions; no trade was placed. Strict cutoff excludes one later-released label and none are exactly on the cutoff.
- For the 37 sub-threshold cases, median T-60 net EV is $0.00792 ($0.1584% of requested gross) against the required $0.05. Median p_D exceeds break-even by 0.0808 percentage points. The same-intent T-59 shadow has 35 priceable fills; its descriptive cutoff-safe PnL is not a strategy result. The EV waterfall attributes the median decline mainly to paying the T-60 ask; full-depth walking adds no further median decline for this set.
- D improves saved OOF and historical holdout log-loss/Brier overall, and all months are reported including October. Of 131 development OOF decisions at the frozen 1% hurdle, D also improves both metrics; no holdout decision meets that hurdle. Continuous full-sample associations do not show quality gains concentrated at small corrections or higher spreads/ask premiums.
- The final model splits 28 times on `d_btc_minus_market` (72.1% of gain), 12 times on `futures_index_basis_rel_1m` (23.7%), and 3 times on `btc_sigma_5m` (4.2%). It does not split on raw market logit, BTC returns, or spreads. Since `d` contains the market logit, this does not isolate incremental BTC information.
- Report and tables: [execution diagnostic](../reports/btc_preopen/btc_conditional_market_offset_20261018_execution_diagnostic.md) and [diagnostic tables](../reports/btc_preopen/btc_conditional_market_offset_20261018_diagnostics/). Reproduce without arguments using `python run_btc_conditional_market_offset_diagnostics_20261018.py` (22.7 s). Five new focused tests and four existing experiment tests passed. No training, tuning, policy change, archive replay, data fetch, or trading occurred.

## BTC market-basis-volatility interaction experiment — 2026-10-17

- Status: Completed: 18 sequential LightGBM fits, development selection, pre-holdout freeze, one descriptive holdout scoring pass, paired quality/economic results, interaction diagnostics, and report. Holdout was not used for any selection.
- Next resumable step: No model/policy changes are planned from this exposed holdout; see the experiment report for the recorded result and reproduction command.
- Results and artifacts: [experiment report](../reports/btc_preopen/btc_market_basis_vol_interaction_20261017.md), [interaction grid](../reports/btc_preopen/btc_market_basis_vol_interaction_20261017/interaction_grids.csv), and saved predictions/checkpoints under `data/analysis/polymarket/BTC/btc_market_basis_vol_interaction_20261017/`. M1's development point improvement over M0 was not statistically clear, its direction differed between May and June, and neither model was profitable after costs on holdout.

## BTC predicted-EV ranking diagnostic — 2026-10-17

- Status: Completed a development-only diagnostic using the saved 8,675 OOF predictions each for selected M1, M0, and previous_D. No holdout predictions, labels, or outcomes were used; only development condition IDs were retained from snapshot coverage before valuation. No predictions, BTC/VP/RP features, models, policy, or archive replay were regenerated.
- The preregistered candidate table prices both sides at T−60 with the existing fee/depth engine, keeps the best priceable side even at nonpositive EV, then reprices that same side and $5 request at T−59. The funnel has 7,409 T−60-priceable candidates per model; M1 has 7,356 T−59 fills, all released by the July 1 cutoff. This is a counterfactual diagnostic table, not a frozen-policy trade list.
- M1's OLS ranking slope for positive EV is +0.635 (95% 3-day UTC block CI −1.697 to +2.618); after T−59 repricing it is +0.450 (−2.006 to +2.505). The T−60 point slope is positive in May and June, but both intervals include zero; T−59's monthly point directions differ. Treat this as too little information to distinguish a useful ranking from no ranking.
- At EV ≥1%, M1's average realized-minus-T−60-EV gap is −$0.264 per filled $5. The mean execution component is effectively $0.000; the mean probability residual is −$0.263. The residual is not by itself evidence of calibration error. The decomposition passed numerically on all 22,062 comparable model-market executions, with maximum absolute error $1.78×10⁻¹⁵.
- Report, fixed-bin and decomposition summaries, ranking/bootstrap summaries, and plot: [diagnostic report and artifacts](../reports/btc_preopen/btc_ev_ranking_diagnostic_20261017/). The full local candidate table and frozen input manifest are under `data/analysis/polymarket/BTC/btc_ev_ranking_diagnostic_20261017/`.
- Four focused tests and Python compilation passed. No follow-up experiment is started automatically; these intervals remain conditional on the selected development models and do not remove selection optimism.

## BTC M1 correction shrinkage — 2026-10-18

- Status: Completed a single-parameter calibration of the saved causal M1 development OOF corrections. No model was retrained; no features, OOF predictions, or holdout rows were regenerated or used.
- The unweighted May fit used 5,252 rows with labels available by 2026-06-01 and selected `alpha=0.074270374954`. The saved raw corrections reproduce `p_market` at alpha 0 (maximum floating-point error 1.11e-16) and saved `p_M1` exactly at alpha 1. The earlier M1 configuration was selected using May and June, so June is conditional on that selection and is not an independent evaluation of the full procedure.
- On the 3,422 June OOF rows, calibrated-minus-original M1 was +0.000772 log-loss and +0.000386 Brier; both 95% paired 3-day block intervals include zero. Calibrated-minus-market was −0.000124 log-loss and −0.000062 Brier, also with both intervals including zero. The mean absolute correction from market fell from 0.016675 for M1 to 0.001239 after shrinkage.
- Recomputed both T−60 sides for every June market and each probability variant. The calibrated variant made no 1%-EV decisions and had no transactions. Original M1 qualified 801 markets, filled and settled 792, and returned −$38.2725 net on $3,960 turnover after $138.5985 fees. On those 792 executions, predicted T−60 EV summed to +$77.2068 and realized result to −$38.2725; the −$115.4793 gap decomposes into −$0.5383 execution change and −$114.9410 probability residual. With no calibrated executions, the change in that economic gap is not measurable and the quality point estimate does not demonstrate an edge.
- The first economics attempt omitted native UP/DOWN token IDs and was discarded; the corrected run used the same frozen alpha and predictions. No variant was selected after seeing June results. The corrected freeze SHA-256 is `941d49973a72794d9d675c027f8472edc046dad1836cbea57a0ffcd47ab86ce1`.
- Report: [M1 correction shrinkage](../reports/btc_preopen/btc_m1_correction_shrinkage_20261018/report.md). Runner: `python run_btc_m1_correction_shrinkage_20261018.py`. Predictions, manifest, June execution ledger, and runtime/memory record are under `data/analysis/polymarket/BTC/btc_m1_correction_shrinkage_20261018/`.
- Runtime was 5.38 s with 1.70 GiB peak working set. Five focused tests, Python compilation, and `git diff --check` passed. No follow-up experiment, holdout evaluation, deployment, or trading was started.

## BTC PMXT empty partition pilot and diagnostics — 2026-10-19

- Audited only the frozen 2026-06-13T12, 2026-06-20T12, and 2026-06-28T12 source archives. All 132 row groups (137,377,951 metadata rows) were read using HTTP Range within a conservative 1.30 GiB payload bound. None contained an exact `market` match from the full frozen 33,482-market index. The original selector and an independent raw-byte/UTC reference filter agreed. This explains these three current objects only; the remaining 381 hours and historical source identity are unverified.
- Corrected `fixed5_skip_reason` for an available T-59 snapshot with zero observed events. Added daily market, available-input, decision, execution, and data-status fields so no market data, no available inputs, and decisions without fills are distinguishable. Regenerated dependent diagnostics and reports from saved artifacts; saved prediction, decision, execution, and PnL values were preserved.
- Pilot configuration, metadata, counters, source examples, and limitations: [provenance report](../reports/btc_preopen/btc_empty_partition_provenance_20261019.md) and [pilot evidence](../reports/btc_preopen/btc_empty_partition_pilot_20261019/). The rough estimate to inspect the other 381 objects is about 98.5 GB of relevant compressed columns and six serial hours. No mass rebuild, training, C/X rerun, tuning, or full replay was started.
- The focused audit regression tests, Python compilation, and `git diff --check` passed.

## 2026-10-20 — BTC market dynamics and action value

Experiment `btc_market_dynamics_action_value_20261020`: the original run report is a pre-strict-availability snapshot and is superseded by the integrity follow-up below. It recorded 633 evaluation markets before the four history-audit recoveries and did not reject RAW OOF rows whose availability timestamp was missing. Models A/B/C/D and economic scoring were not run. The frozen development cutoff remains exclusive `2026-07-01T00:00:00Z`; no holdout rows were read or scored, live configuration is unchanged, and no orders were submitted.

### BTC dynamic-history audit - 2026-10-20

- The separate audit `btc_dynamic_history_audit_20261020_v1` confirmed a runner bug: `book_reset_count` incremented before replay acceptance for every `book` message. It now increments only for an accepted full-book initialization or a change to the normalized native bid/ask levels. The shared replay and the 21 H features are unchanged. Four of 992 primary book-reset rejects had only accepted, full-state-identical snapshots and passed independent source, window, and feature checks; the other 988 had accepted state-changing snapshots and remain rejected. No cross-side, stale-event, ambiguity, quote-validity, initialization, denominator, or time-boundary gate was relaxed.
- Historical book-history-only result, before strict RAW OOF availability was enforced: 2,397/6,796 accepted after four verified book-history recoveries; its 637 evaluation markets, 908/1,000 fold-1 q=$5 markets, and 1,760/2,279 released labels are legacy comparison counts, not the current gate.
- Independent checks covered 5,876 endpoints, 14,690 S values, 1,260 H values for original accepts, and all 84 H values for the four recovered markets; no mismatches. Source continuity was complete for the 6,796 audited markets. Earlier official-market coverage before the local index begins on 2026-04-15 17:05Z remains unverified; 296,590 earlier RAW OOF rows have no recorded prediction-availability timestamp. Three missing event-hour partitions were outside all sampled source windows.
- Audit report and versioned manifest: [dynamic-history audit](../reports/btc_preopen/btc_dynamic_history_audit_20261020.md) and [audit manifest](../reports/btc_preopen/btc_dynamic_history_audit_20261020_manifest.json). Detailed market table, source hashes, traces, and checkpoints remain outside Git under `data/analysis/polymarket/BTC/btc_dynamic_history_audit_20261020_v1/`.
- Next allowed step: obtain and independently verify earlier official market IDs, event-history coverage, RAW OOF availability, and compatible T−60/T−59 inputs; then recount the same frozen gate. Do not treat 1,363 evaluation markets or 92 training markets as a forecast of recoverable observations. No mass backfill was performed. No holdout rows were read or scored, live settings were unchanged, and no orders were submitted.

### BTC dynamic-history integrity follow-up - 2026-10-20

- Resolved the feature-source hash mismatch: the frozen hash matches an orphan 9,360-byte blob with one extra final LF and no owning commit; the current 9,359-byte feature source at `3d95f641288f57e5f7d4c9ed77c621b5f678daaf` has identical AST/semantics and matches the run manifest. The frozen protocol was not edited.
- Corrected the full RAW OOF inventory to 318,560 finite development predictions through 2026-06-30 23:50Z. All 318,560 lack `prediction_available_at_utc`; the 296,590 figure is only the subset before the local market-index start. Earlier rows are also conditional on full-development feature selection and tuning, so they are not causal evidence for the complete pipeline.
- Added explicit development-only input and cutoff/label-horizon checks in the pre-open data preparation and volume-profile paths. The required separate CSV is absent; the wider research-cutoff source was not scanned. Synthetic boundary tests passed.
- This earlier follow-up had not yet recomputed the gate with strict prediction timestamps. Its 637/2,000 and 908/1,000 counts are superseded and are not current results. Details: [integrity and availability report](../reports/btc_preopen/btc_dynamic_history_integrity_20261020.md).

### Strict RAW OOF availability gate - 2026-10-20

- Recomputed with Arrow development predicates before materialization and the unchanged frozen fold dates, thresholds, H feature definitions, and history qualification. Current count: 0 eligible evaluation markets, 0 days, 0 nonempty folds; per fold: 1,760/2,279 official labels remain released, but 0/0 have a proven on-time RAW feature and 0/0 q=$5 two-sided markets are usable with that feature. Gate: **FAIL / blocked by prediction availability**.
- Among 21,962 local official development market starts, 21,961 join to RAW OOF; all 21,961 joined rows have unproven availability and none is late. One development market start has no RAW OOF row. Among the 6,796 history-audit candidates, all 6,796 have unproven prediction availability: 2,393 previously passed history, four more passed the independently verified book-history correction, and 4,399 still fail history/source gates. These cause counts overlap.
- The 1,853/1,856 local event-hour partitions and audited book-history gaps remain a separate history limitation. A small, source-filtered Binance probe confirms the BTCUSDT USD?-M klines and BTCUSD index-kline endpoints return development-only one-minute samples at the start of the needed history and immediately before cutoff; it does not establish complete coverage or prediction availability. No full archive was downloaded.
- The separate development CSV remains absent. No model, tuning, economic scoring, or holdout rows were processed. See [strict availability manifest](../reports/btc_preopen/btc_dynamic_prediction_integrity_20261020_manifest.json).

### BTC dynamic-history experiment closeout - 2026-10-20

- Status: `CLOSED_BLOCKED_DATA_AND_RAW_PROVENANCE`. This is a data/provenance block, not a negative strategy result. The frozen protocol, data, results, and earlier status records are preserved; no holdout data or live settings were touched.
- The original strict gate remains `FAIL` with 0 qualified observations. RAW availability is unproven for all 318,560 saved OOF predictions; earlier predictions are also future-conditioned by full-development feature selection/tuning. These are separate prediction-provenance blockers.
- Book coverage is independently separate: 637 is the auxiliary book/H result for the selected pool when the RAW gate is omitted; 44 evaluation markets form the independent-control scope. Neither number is a pass of the frozen gate. Another 12,892 official evaluation starts remain unresolved (4,232 H rejects plus 8,660 outside the audit selector), with no additional recoveries proven by preflight.
- Resume only after source-verified book data can meet the frozen thresholds and causal predictions have evidence of input and prediction availability before their deadlines. Any assumed-latency reconstruction requires its own versioned protocol. No further audit, download, fit, economic scoring, or holdout work was started for closeout.
- Closeout report and manifest: [dynamic-history feasibility and closeout](../reports/btc_preopen/btc_dynamic_history_feasibility_20261020.md), [manifest](../reports/btc_preopen/btc_dynamic_history_feasibility_20261020_manifest.json).

## ESN audit r4 checkpoint — 2026-10-20 22:21:14 CEST

- Stage: `frozen r4 preflight complete`.
- Next resumable step: `architecture search anchors, then adaptive search`.
- Detail: loaded 2,660,546 permitted raw rows and 2,649,226 BASE70 rows; exported 48 original trials; old measured search was 1721.5s for 48 trials and old downstream was 115.3s for two candidates; new runner cap is 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 22:23:07 CEST

- Stage: `pretrial runner correction and safe resume`.
- Next resumable step: `architecture search anchors`.
- Detail: the anchor counter failed before scoring; identity migration verified all 6 anchors were still WAITING and zero trials had outcomes; preserved 3.376s in the four-hour cap.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 22:23:07 CEST

- Stage: `frozen r4 preflight complete`.
- Next resumable step: `architecture search anchors, then adaptive search`.
- Detail: loaded 2,660,546 permitted raw rows and 2,649,226 BASE70 rows; exported 48 original trials; old measured search was 1721.5s for 48 trials and old downstream was 115.3s for two candidates; new runner cap is 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 22:25:12 CEST

- Stage: `frozen r4 preflight complete`.
- Next resumable step: `architecture search anchors, then adaptive search`.
- Detail: loaded 2,660,546 permitted raw rows and 2,649,226 BASE70 rows; exported 48 original trials; old measured search was 1721.5s for 48 trials and old downstream was 115.3s for two candidates; new runner cap is 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 22:26:38 CEST

- Stage: `frozen r4 preflight complete`.
- Next resumable step: `architecture search anchors, then adaptive search`.
- Detail: loaded 2,660,546 permitted raw rows and 2,649,226 BASE70 rows; exported 48 original trials; old measured search was 1721.5s for 48 trials and old downstream was 115.3s for two candidates; new runner cap is 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 22:28:01 CEST

- Stage: `frozen r4 preflight complete`.
- Next resumable step: `architecture search anchors, then adaptive search`.
- Detail: loaded 2,660,546 permitted raw rows and 2,649,226 BASE70 rows; exported 48 original trials; old measured search was 1721.5s for 48 trials and old downstream was 115.3s for two candidates; new runner cap is 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-20 23:58:41 CEST

- Stage: `architecture search checkpoint`.
- Next resumable step: `input-group anchors and adaptive input search`.
- Detail: 78 attempted architecture trials; 6/6 required family/topology anchors complete; active runner time 5515.7s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-21 00:30:09 CEST

- Stage: `input-group search checkpoint`.
- Next resumable step: `family finalists and full-set portfolio probe`.
- Detail: 22 attempted input trials; 18/18 required family/group anchors complete; active runner time 7403.6s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-21 00:30:11 CEST

- Stage: `portfolio selection checkpoint`.
- Next resumable step: `search-validation LightGBM finalist evaluation`.
- Detail: tested 9 family finalists; selected 0 portfolio members after incremental full-set probes; active runner time 7405.3s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-21 00:48:37 CEST

- Stage: `search-validation LightGBM checkpoint`.
- Next resumable step: `write report and manifest`.
- Detail: evaluated 9 variants on 52,120 common validation decisions with 3 reservoir seeds crossed with 3 LightGBM seeds; active runner time 8510.9s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-21 00:48:37 CEST

- Stage: `r4 complete on search-validation only`.
- Next resumable step: `none`.
- Detail: report `reports/btc_preopen/btc_esn_architecture_audit_20261020.md`; manifest `data/analysis/polymarket/BTC/btc_esn_architecture_audit_20261020_r4/audit_manifest.json`; active runner time 8510.9s of 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN audit r4 checkpoint — 2026-10-21 09:11:34 CEST

- Stage: `corrected r4 input-group study and post-search boundary diagnostic complete`.
- Next resumable step: `none`.
- Detail: corrected study 59 trials, 18/18 anchors; final active compute 10850.8s of 14,400s.
- Scope: fit-core, correction-fit, and search-validation ending `2025-07-01T00:00:00Z`; no reads beyond that cutoff.

## ESN r4 interpretacja domknięta — 2026-10-21

### Wykonane i potwierdzone

- Na podstawie kodu i zapisanych artefaktów wskazano downstream lidera: `single/ring`, 1×128, architektura study trial 61 (`44e399a127401eb4e7ff0fa6`), średnia sparowana Δ log-loss `+0.000078732` na `search_validation`.
- Zestawiono per-seed wyniki lidera i portfela: pełny crossed grid 3 seedów reservoiru × 3 seedów LightGBM; single dodatni w 9/9 komórek, portfel dodatni w 3/9 i ze średnią `−0.000046807`.
- Wszystkie sześć par R4 rodzina×topologia ma co najmniej jednego ocenionego finalistę LightGBM. Probe wybrał dwumodelowy portfel, ale selekcja downstream nie zastąpiła go najlepszym single.
- Poprawione wejścia study są zgodne w 59/59 efektywnych konfiguracji; cache identity zawiera rzeczywiste grupy i kolumny.
- Powstały maszynowo czytelne tabele porównania rodzin, wyników seedów, rankingów oraz śladu probe portfela. Pełna interpretacja znajduje się w [raporcie audytu ESN](../reports/btc_preopen/btc_esn_architecture_audit_20261020.md).

### Wykonane z ograniczeniami

- Wnioski są selekcyjne dla `search_validation` 2025-01-01–2025-07-01, 52 120 wierszy; nie są niezależnym potwierdzeniem.
- Probe kontra LightGBM ma korelację rang `−0.4667` w dziewięciu finalistach; to opis wyselekcjonowanej puli. Downstream granic parametrów nie było osobnym study.
- Sygnały dolnej granicy leak i sparse connectivity pochodziły z probe; top 7 prób to `deep/ring`, top 4 sparse to `deep/sparse`. To nie uzasadnia automatycznego rozszerzenia zakresów.
- Błędne 22 próby zużyły 1887.9 s, ale nie przekazały obserwacji do świeżego samplera poprawionego study. Poprawiony etap ukończył 59 prób i 18/18 kotwic; cały przebieg zamknął się w 10 850.8 s z limitu 14 400 s.
- Seed grid 3×3 pozwala opisać wpływ obu seedów warunkowo, lecz nie daje wielu powtórzeń w komórce ani szerokiego wniosku o stabilności.

### Niewykonane

- Nie uruchomiono nowego study, treningu, generowania stanów ani ponownej selekcji na `search_validation`.
- Nie odczytano holdoutu ani danych, predykcji lub wyników confirmation; nie zmieniono granic splitu ani modelu live.
- Nie oceniono `dense` downstream w R4 i nie rozszerzono zakresów hiperparametrów.

### Rekomendowany następny krok

- Zamknąć obecny etap bez dalszych obliczeń. Zachować `44e399a127401eb4e7ff0fa6` jako prowizorycznego kandydata do oddzielnie zdefiniowanego potwierdzenia; portfel nie jest zwycięzcą downstream.
- Koszt modelowy zamknięcia: 0 s nowych fitów i stanów. Referencyjny koszt zapisanej poprawionej oceny downstream: 499.3 s dla 10 wariantów, w tym 224.3 s generowania cech i 269.7 s w 93 fitach LightGBM; nie traktować go jako estymacji chronionego confirmation.

## ESN expanded search preregistration - 2026-10-21

- Stage: fit-only cost benchmark complete; expansion protocol frozen before any new screening trial.
- Benchmark: 41 configurations, each on the first 43,200 fit rows (`2020-06-09T09:33:00Z` through `2020-07-09T09:32:00Z`); 221.0s total, 1.04 GiB peak process working set, one CPU worker and four native threads. The measured two-layer deep 2,048-unit cases took 32.85-34.03s per fragment; `parallel_deep` took 17.14-17.62s. Full-cache estimates across three reservoir seeds are about 105 and 54 minutes, so both families are capped at 1,024 units; `single` and `parallel` remain eligible through 2,048. Dense is capped at 256 and orthogonal at 512.
- Frozen targets: 300 valid unique screens from an initial 240 candidates (60 per family) and up to 480 proposals; 60 downstream candidates, including 18 slots selected stratified without probe ranks; finalists use three reservoir seeds crossed with three LightGBM seeds. Compute cap is 43,200s with caps of 27,900s screening, 3,000s exploratory downstream, and a 12,300s finalist/portfolio stage budget; its 1,500s headroom preserves the required 10,800s final reserve after runner overhead.
- Expanded log ranges: leak `0.0001-1.0`, spectral radius `0.01-2.0`, input scaling `0.0001-10.0`, positive bias `0.0001-3.0` plus zero, and sparse average degree `2, 4, 8, 16, 32`. The benchmark report compares them with observed R4 ranges and gives per-configuration throughput, latency, PCA/probe cost, edges, and checkpoints.
- Inputs remain the existing fit-core, correction-fit, and `search_validation` cache ending `2025-07-01T00:00:00Z`. No rows or results beyond that cutoff were read. Confirmation, holdout, live configuration, and Polymarket replay remain excluded.
- Protocol: [expansion configuration](../configs/research/btc_esn_expansion_20261021.json); [fit-only benchmark report](../reports/btc_preopen/btc_esn_expansion_20261021_benchmark.md). The screening runner will start only after the frozen code/configuration commit is pushed.

## ESN expanded search — 2026-10-21 13:42:13 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 28594782208, 'disk_free_bytes': 348410232832, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 13:50:23 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 10 unique configs attempted; 9 valid screens; active runner time 490.4s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 13:51:25 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 21443158016, 'disk_free_bytes': 347750686720, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 13:59:09 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 20 unique configs attempted; 18 valid screens; active runner time 954.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:03:24 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 23377928192, 'disk_free_bytes': 346949967872, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:10:16 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 30 unique configs attempted; 28 valid screens; active runner time 1515.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:24:16 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 40 unique configs attempted; 37 valid screens; active runner time 2355.6s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:34:19 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 50 unique configs attempted; 47 valid screens; active runner time 2958.6s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:43:57 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 60 unique configs attempted; 57 valid screens; active runner time 3536.6s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 14:50:42 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 70 unique configs attempted; 66 valid screens; active runner time 3941.2s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:06:33 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 80 unique configs attempted; 76 valid screens; active runner time 4892.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:10:20 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 90 unique configs attempted; 85 valid screens; active runner time 5119.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:15:53 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 100 unique configs attempted; 92 valid screens; active runner time 5452.6s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:22:39 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 110 unique configs attempted; 101 valid screens; active runner time 5858.9s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:29:06 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 120 unique configs attempted; 109 valid screens; active runner time 6245.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:44:11 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 130 unique configs attempted; 119 valid screens; active runner time 7150.9s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 15:54:05 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 140 unique configs attempted; 126 valid screens; active runner time 7744.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:00:55 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 150 unique configs attempted; 134 valid screens; active runner time 8153.9s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:15:06 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 160 unique configs attempted; 139 valid screens; active runner time 9005.4s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:28:17 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 170 unique configs attempted; 146 valid screens; active runner time 9796.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:34:38 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 180 unique configs attempted; 151 valid screens; active runner time 10177.5s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:37:20 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 190 unique configs attempted; 159 valid screens; active runner time 10339.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:40:08 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 200 unique configs attempted; 166 valid screens; active runner time 10507.2s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:43:06 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 210 unique configs attempted; 172 valid screens; active runner time 10685.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:45:29 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 220 unique configs attempted; 179 valid screens; active runner time 10828.3s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:50:51 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 230 unique configs attempted; 188 valid screens; active runner time 11150.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:54:50 CEST

- Stage: `initial stratified screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 240 unique configs attempted; 195 valid screens; active runner time 11389.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 16:55:52 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 54110511104, 'disk_free_bytes': 337746292736, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:00:08 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 250 unique configs attempted; 204 valid screens; active runner time 11644.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:03:16 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 260 unique configs attempted; 214 valid screens; active runner time 11832.4s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:05:18 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 270 unique configs attempted; 223 valid screens; active runner time 11955.0s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:09:33 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 280 unique configs attempted; 232 valid screens; active runner time 12209.3s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:19:26 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 290 unique configs attempted; 240 valid screens; active runner time 12802.3s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:28:38 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 300 unique configs attempted; 250 valid screens; active runner time 13354.3s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:30:43 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 310 unique configs attempted; 259 valid screens; active runner time 13480.0s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:34:14 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 320 unique configs attempted; 268 valid screens; active runner time 13690.5s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:38:45 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 330 unique configs attempted; 278 valid screens; active runner time 13961.7s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:43:11 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 340 unique configs attempted; 287 valid screens; active runner time 14227.6s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:47:41 CEST

- Stage: `adaptive probe-guided screening`; next resumable step: `resume_screening_or_downstream`.
- Detail: 350 unique configs attempted; 297 valid screens; active runner time 14498.1s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 17:48:16 CEST

- Stage: `screening complete or budget reached`; next resumable step: `exploratory LightGBM downstream`.
- Detail: 300 valid unique configs; 60 downstream slots selected, including 18 (30.0%) stratified independently of probe rank.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:36:47 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 54127353856, 'disk_free_bytes': 331789946880, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:36:47 CEST

- Stage: `screening complete or budget reached`; next resumable step: `exploratory LightGBM downstream`.
- Detail: 300 valid unique configs; 60 downstream slots selected, including 18 (30.0%) stratified independently of probe rank.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:37:35 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 54092517376, 'disk_free_bytes': 331789946880, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:37:35 CEST

- Stage: `screening complete or budget reached`; next resumable step: `exploratory LightGBM downstream`.
- Detail: 300 valid unique configs; 60 downstream slots selected, including 18 (30.0%) stratified independently of probe rank.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:39:52 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 54091141120, 'disk_free_bytes': 331789930496, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:39:52 CEST

- Stage: `screening complete or budget reached`; next resumable step: `exploratory LightGBM downstream`.
- Detail: 300 valid unique configs; 60 downstream slots selected, including 18 (30.0%) stratified independently of probe rank.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:40:47 CEST

- Stage: `frozen preflight complete`; next resumable step: `initial stratified screening`.
- Detail: resource snapshot {'cpu_logical_processors': 20, 'cpu_model': 'Intel64 Family 6 Model 183 Stepping 1, GenuineIntel', 'platform': 'Windows-11-10.0.26300-SP0', 'physical_memory_bytes': 68366831616, 'available_memory_bytes': 54100086784, 'disk_free_bytes': 331789406208, 'gpu_detected': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'reservoir_gpu_used': False, 'workers': 1, 'native_threads': 4}; frozen protocol targets 300 valid screens and 60 downstream candidates; active cap 43,200s.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:40:48 CEST

- Stage: `screening complete or budget reached`; next resumable step: `exploratory LightGBM downstream`.
- Detail: 300 valid unique configs; 60 downstream slots selected, including 18 (30.0%) stratified independently of probe rank.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — 2026-10-21 18:57:20 CEST

- Stage: `development search complete`; next resumable step: `none`.
- Detail: 300 valid unique screens, 60 downstream configurations, 5 finalists; selected `best_single` at ΔLL +0.000104617; report `reports/btc_preopen/btc_esn_expansion_20261021.md`.
- Scope: fit through 2024-07-01 and search validation through 2025-07-01; no confirmation or holdout reads.

## ESN expanded search — final record

- Completed on development `search_validation`: 300 valid unique screens, 54 infeasible/unstable proposals, 60 downstream candidates (18 selected independently of probe rank), and 5 finalists evaluated across 3 reservoir × 3 LightGBM seeds.
- Selected `best_single` candidate `2f219d315f0715d8501df6de`: mean paired ΔLL `+0.000104617`, SD `0.000068119`, positive in 8/9 pairs. Every tested portfolio pair scored below that single candidate; the prior `single/ring` 1×128 configuration also scored positive (`+0.000062631`) on the new seed grid.
- Active runner time was 18,487.5 s including 7 resumes. The finalist/portfolio reserve remained 12,300 s (28.5% of the 12-hour cap). The exploratory stage cap was amended to 14,000 s based on observed feature-generation cost; see `reports/btc_preopen/btc_esn_expansion_20261021_budget_amendment.md`.
- This remains a development search result, not independent confirmation. Confirmation was not read; no holdout rows were materialized or evaluated. Live configuration and Polymarket replay were not changed or run.
- Full results, ranges, per-seed results, selection trace, latency, artifacts, run commands, and frozen source hashes: `reports/btc_preopen/btc_esn_expansion_20261021.md`. Preregistered execution commit: `253e3a8acf47aa064a44a0cae9d997a863d24d13`; post-run resume fixes: `d78189f`.
- Validation after the resume fixes: `py_compile` passed and 37 ESN reservoir, architecture audit, and expansion tests passed.

## ESN focused follow-up preregistered - 2026-10-22

- Scope remains fit-core, correction-fit, and existing `search_validation` through 2025-07-01. No confirmation or holdout data will be read; no split changes, live activation, or Polymarket replay.
- Frozen protocol: 120 proposals; 18/30 downstream evaluations around sparse/512 and 12/30 architecture exploration; 20/30 promotions independent of probe rank; finalist 3x3 reservoir/LightGBM grid; PCA4 ablation; eight-feature causal-history control; at most one conditionally triggered new portfolio pair.
- New runner cap: 43,200 active seconds including resumes, with 18,000 seconds reserved for finalists and final comparisons. Candidate ranges, seeds, selection, fixed monthly slices, and stop rules: `reports/btc_preopen/btc_esn_focused_20261022_protocol.md`.
- Next step: run or resume `python run_btc_esn_focused_20261022.py`. This protocol is exploratory and does not provide independent confirmation.


## ESN focused search complete - 2026-10-22

- Completed all 120 frozen screens (114 valid), 30 preliminary downstream fits, 9 ESN finalists on the full 3x3 seed grid, PCA4 and simple-history comparisons; no portfolio pair met the preregistered trigger.
- Selected development leader: `simple_memory_PCA8`, mean search-validation dLL `+0.000136588` (3/3 LightGBM seeds positive); best ESN finalist: `best_local_preliminary`, `+0.000101431` (9/9 seed pairs positive). These are development results on the reused validation interval, not independent confirmation.
- Active runner time: `10,404.1s` of the `43,200s` cap. Confirmation/holdout remained unread; live configuration and Polymarket replay were not used.
- Full report: `reports/btc_preopen/btc_esn_focused_20261022.md`. Resume orchestration fixes and preserved run identity are documented in the report and local `execution_hotfix.json` artifact.

## BTC candidate quality freeze complete - 2026-10-22

### 1. Development selection comparison

- Froze and compared A `BASE70`, B `BASE70 + simple_memory_PCA8`, C `BASE70 + focused best ESN PCA8`, and preregistered D `BASE70 + memory + ESN`. D was frozen before its fit. All model and transform fitting used fit-core only; scores use the previously reused `search_validation` through 2025-07-01. The common scoring set has 52,120 decisions.
- Uniform-ensemble log loss / Brier / AUC: A `0.692375219 / 0.249614437 / 0.524217`; B `0.692210070 / 0.249532059 / 0.525545`; C `0.692255246 / 0.249554627 / 0.524743`; D `0.692135666 / 0.249495066 / 0.525778`.
- D−B log-loss improvement is `+0.000074403`, but its paired 95% block interval is `[-0.000003351, +0.000156894]` and crosses zero. This run does not establish incremental ESN information beyond B. The B−A interval is positive on this reused validation set, but the interval does not account for prior search and repeated use of the interval.
- Full metrics, all six paired intervals, matched LightGBM seeds, prediction-source audit, hashes, exact parameters, and run details: `reports/btc_preopen/btc_candidate_quality_freeze_20261022.md`.

### 2. Technical freeze and bundle readiness

- Local frozen bundles and predictions: `data/analysis/polymarket/BTC/btc_candidate_quality_freeze_20261022/`; ordered schemas and manifests are included. Model export and prediction save/load checks passed.
- Fresh-process replay reproduced the memory and all three ESN feature representations exactly across 2,660,546 development stream rows; checkpoint/resume, batch/stream equality, and future-perturbation prefix checks passed. All transforms are fit-core-only.
- Main runner active time `156.74s` (4-hour cap), peak working set `3.10 GB`; one worker and four native threads. Detailed cold-start, update, and inference latency plus hardware/resource readings are in the report.
- Run command: `python run_btc_candidate_quality_20261022.py`. No live activation or Polymarket replay was run.

### 3. Non-search evaluation and exposure

- The former confirmation interval, 2025-07-01 through 2026-07-01, has already been used in earlier model comparisons; it is exposed and cannot serve as a fresh test. The project holdout, 2026-07-01 through exclusive 2026-10-07, also has prior historical result exposure recorded in the research contract. Neither interval's inputs, predictions, labels, or scores were opened for this task.
- The protected-data gate remains `allow_protected_data: false`; `python run_btc_candidate_holdout_20261022.py` exits before importing a data pipeline or opening protected files. A protected scorer is not implemented, and no external test was run. Any later authorized evaluation must be reported as historical/exposed, not unseen.

## Frozen A/B/C/D target and economic attribution complete - 2026-10-23

- Used only the frozen v3 candidate predictions, Binance OHLCV, Gamma labels, and existing 1,143-row economic and portfolio ledgers. No refit, training, Optuna, split change, full replay, policy adjustment, or trade was run. Both confirmation and holdout remain historically exposed.
- Reconstructed the Binance `Close[Opened+6m] >= Open[Opened+2m]` target for all 133,340 prediction rows from all five one-minute COIN-M index candles; every saved label matched. Exact market identity, start/end alignment, Gamma series 10684, slug epoch, event start, condition IDs, token orientation, and one-hot outcome checks passed for all 79,678 matched rows; 79,650 had a valid official label.
- Binance/Gamma disagreements: confirmation 1,980/51,430 (3.85%); holdout 2,213/28,220 (7.84%). No implementation or join error was found. All 4,193 disagreements remain unresolved at the price-cause level because Gamma stores final one-hot outcomes but not the Chainlink TWAP report values/timestamps. The old 1,426-report local Chainlink cache does not overlap these evaluation windows; the authenticated historical API is the next data dependency.
- On the sparse 1,143-market confirmation economic sample, A made 424 independent trades for −$108.80, B made 396 for +$28.01, and D made 380 for +$22.66. A/B share 342 same-side trades, have no opposite-side decisions, and differ through 82 A-only and 54 B-only actions. A’s account accepted 285 trades, rejected 139 for insufficient cash, and ended at $4.58 with no credit; B and D had no funding rejections, so their independent and funded PnL match.
- ESN addition (D vs B) changed 86 decisions: 35 D-only trades added +$16.00; 51 B-only trades omitted had earned +$21.35; net D−B is −$5.35 on this sample, with zero side reversals and no evidence of stable deterioration. Full target, loss, decision, fee, account, concentration, and daily attribution tables are retained in the local analysis output directory.
- Report: `reports/btc_preopen/btc_candidate_attribution_20261023.md`; frozen input protocol and runner: `reports/btc_preopen/btc_candidate_attribution_20261023_protocol.json`, `run_btc_candidate_attribution_20261023.py`. Output: `data/analysis/polymarket/BTC/btc_candidate_attribution_20261023/` (local, not versioned). Runner validation passed; active runtime 7.07s and sampled peak working set 613,040,128 bytes.
- Next step: verify authenticated Chainlink report coverage and cost, then reconstruct the official labels from the exact stream reports for the same frozen confirmation/holdout windows. Keep both periods labeled exposed; do not fit models, alter thresholds, or replay trades as part of that target audit.

## Technical continuation checkpoint - 2026-10-25

- T0001-T0003 test causes were isolated and fixed without changing model behavior, live runtime settings, or submitting orders. The direct full discovery passed 680/680 tests in 45.157 s (exit code 0).
- The standalone BTC VP optimizer now requires the frozen 2026-07-01 development cutoff and rejects the current mixed-period CSV in a chunked `Opened`-only scan before loading feature columns. No Optuna/study was run. Historical execution and model/feature lineage remain **UNKNOWN**.
- T0007 code now separates the T-60 information cutoff from the T-59 prediction-ready/execution deadline, preserves actual UTC event/receive/ready times, uses monotonic durations, and refuses late book observations for historical pricing. Unit tests pass; real receive/compute timing remains **UNKNOWN**.
- T0004 preflight at 2026-10-25 22:44 UTC: Binance time passed (HTTP 200, valid schema); Gamma and CLOB failed DNS. The dedicated collector did not start. Pilot remains 0/3; the read-only database still has two older preflight events and zero market data/windows/checkpoints.
- T0005 remains blocked: no exact official historical Chainlink TWAP reports or TWAP60 L2 history acquired; existing source/access matrix and the 637/2,000, 908/1,000, and RAW OOF timing gates remain unchanged.

That next-step recommendation was superseded on 2026-10-26 by D0017. The historical T0004 preflight and 0/3 pilot status remain unchanged; no DNS diagnostic, collector, or pilot is the active next step.

## Sale-based historical evaluation checkpoint — 2026-10-26

- D0016 records the user's requirement for executed buys and sells with costs. No position may be settled to create a missing exit; a failed/unavailable sale retains the shares, paid fee, and locked cost and makes the result incomplete.
- The active sale trigger/redecision schedule and maximum holding horizon are absent. Existing `close_at_60s`, threshold, and resolution-based studies are historical variants, not an active contract. No development or holdout economics were run.
- The frozen candidate family remains A=BASE70, B=BASE70+simple-memory PCA8, C=BASE70+focused ESN PCA8 (auxiliary), and D=BASE70+memory+ESN PCA8. Exact manifest hashes and source/coverage caveats are in [the gate report](../reports/btc_preopen/btc_historical_sale_strategy_gate_20261026.md).
- The PMXT full-book snapshot with empty bids already initializes the native ask book and has a passing regression. A separate exit-ledger bug was reproduced with a small fixture: an unfilled sale became a resolution payout. The code now retains the open position and returns incomplete PnL; the focused regression suite passed 30/30.
- Current A/B/C/D entry diagnostics have T−60/T−59 entry coverage only; no current sale-path coverage is established. Market-specific exit-gap intervals cannot be listed until the exit schedule and maximum horizon are frozen. The structured inventory records this as UNSPECIFIED rather than fabricating a range.
- E0024's 637/2,000 and 908/1,000 counts remain pre-RAW auxiliary counts; 44 is a verifier sample, and the final RAW-provenance-qualified count is zero.
- D0017 removes the earlier “repair DNS, then run three shadow windows” recommendation from the active queue. No shadow/live process, order, DNS probe, holdout-row materialization/evaluation, training, or source acquisition occurred.

Next resumable step at that checkpoint: T0008 — freeze the sale trigger, decision schedule, maximum holding horizon, order/fill rules, and cash lifecycle before generating market-specific gaps or running a replay. This was superseded by D0018 below.

## Resolution-economics scope checkpoint — 2026-10-26 (D0018/E0036)

- The user clarified that the active BTC strategy is buy UP/DOWN at the frozen T−59 execution and hold through official Gamma resolution. The payout is the planned position-ending event. D0018 supersedes D0016's sale-only objective; D0016 remains binding for inactive sale simulations so a failed sale stays open and never becomes a settlement payout.
- E0036 reused the hash-identified E0031 confirmation ledger only: 1,143 common markets, 2026-04-15 17:35 through 2026-05-18 09:00 UTC. It reproduced fixed-$5 independent PnL A −$108.80, B +$28.01, C +$20.42, D +$22.66, then separately checked the $100 fixed-$5 and 5%-of-free-cash accounts with official payout events, locked cost, fees and cost-basis drawdown. Full tables and hashes: [E0036 report](../reports/btc_preopen/btc_hold_to_resolution_development_20261026.md).
- Fixed-$5 funded ending equity: A $4.58 after 139 insufficient-cash rejections; B $128.01, C $120.42, D $122.66. Maximum drawdown: 96.21%, 55.99%, 69.32%, 72.53%. The 5%-of-free-cash accounts placed 1/1/2/1 trades and ended at $95.00/$95.00/$99.24/$95.00; the D0004 $5 minimum fallback rejected subsequent sub-$5 stakes. These are sparse, previously exposed confirmation diagnostics, not complete development evidence.
- Payout times remain distinct: market end, official `resolved_at_utc`, assumed availability `max(market end, resolved_at)+60s`. Actual redemption availability is not archived; the reused 60-second assumption is idealized and not a verified conservative bound. Historical prediction-ready timestamps are also missing; saved predictions are assumed available at nominal T−60.
- T−60 book coverage exists only for the E0031 intersection and there are zero exact T−60 holdout economic rows. Full development economics remain blocked by source coverage and causal-provenance evidence (T0009). No holdout evaluation, training, tuning, sale-policy research, live/shadow, DNS pilot check or order was run. The fixed holdout remains previously exposed under D0001.
- The E0031 bootstrap intervals for predictive comparisons remain unchanged and cross zero. No stateful portfolio PnL interval is claimed because no valid portfolio bootstrap protocol was frozen in the saved experiment. Earlier negative results, E0024 gates and D0012 rule-source limitations remain unchanged.
- Validation for this code change: settlement ledger regression 3/3, existing replay/accounting tests 24/24 and full `python -m unittest discover -s tests` passed **683/683** in 51.332 seconds (exit 0). Warnings emitted by existing pandas/resource paths did not fail tests.

Next resumable step: T0009 — verify existing local development T−60/T−59 sources, exact market/token/outcome coverage and causal cutoffs; produce the gap manifest before any additional economic calculation. Do not read/use holdout outcomes or acquire paid data.

## T0009 source coverage checkpoint ? 2026-10-26 (E0037)

- E0037 source-only reconstruction completed for the frozen development interval `[2025-07-01, 2026-07-01)`. Protocol SHA256 remains `38a6221f0d904112ead40197583dd3310bb27d9702ec4524e43df0144dca3dc1`; no holdout partitions, outcomes, or PnL were read.
- Full local PMXT replay covered 51,458 Gamma markets across 1,853 hourly parts and 104,859,384 event rows. The verified full replay took 4,942.4 seconds using six workers; the coverage refresh reused verified snapshots. The row-level ignored-data manifest has 105,118 rows and SHA256 `ea0228ad28dedc1f72f8f51eb35d4332a7e67973e0d1f80346c43b2340e09007`.
- The manifest includes 51,458 Gamma rows and 53,660 candidate rows without Gamma IDs. There are 51,430 valid official labels, 9,250 markets with at least one usable native fixed-$5 T-60 BBO side, 5,688 with both sides, 9,333 with at least one usable native fixed-$5 T-59 depth side, and 5,684 labeled rows with predictions and joint T-60/T-59 source coverage under a retrospective assumption. No matched market has a measured prediction-ready timestamp. Candidate pipeline selection/calibration independence remains unproven.
- E0036 T-59 parity passed (27,432 comparisons across 1,143 markets). T-60 parity failed on condition `0xe4d40fb41d0acedbcae8592f00ec3ac0f6e662f89260c11a65443385996537a3`: the reconstructed UP ask was 0.51 while the latest processed BBO reported 0.52. The old entry row recorded zero BBO checks. Raw local events contain no later 0.51-level removal before cutoff; the cause cannot be determined from the local archive. The E0037 economic gate remains blocked, and none of the frozen 60/300/1800/7200-second payout scenarios or account paths was computed. The prior E0036 economics are unchanged.
- The local archive manifest advertises 1,877 development hours; 1,853 parts are local. Twenty-one absent hours from 2026-04-13 19:00 to 2026-04-14 15:00 UTC appear in the public checksum index; three additional advertised hours on 2026-06-11 04:00?06:00 UTC are not local. No data was downloaded. Obadiaha and Kacho did not supply a substitute joint pre-open cohort.
- D0019 records the minimum-order unit clarification: the local Gamma file has only a share-labeled current minimum (5.0 for 80,127 rows) without capture timestamps. The helper now ignores share-labeled fields, accepts only explicit USDC values, and uses the frozen $5 USDC fallback otherwise. This correction was made after the pinned E0037 source-only replay; it did not trigger an economic rerun.
- Focused T0009 tests passed 10/10, T-59 reassessment tests passed 34/34, and full discovery passed 696/696 in 55.837 seconds. Full report: [T0009 E0037 coverage report](../reports/btc_preopen/btc_t0009_resolution_coverage_20261026.md); machine-readable summary: [JSON](../reports/btc_preopen/btc_t0009_resolution_coverage_20261026.json).

Next resumable step: T0009 remains blocked. Explain or repair the T-60 source mismatch using source-backed evidence and rerun exact E0036 parity; before any economics, freeze the corrected minimum-order source identity and establish or explicitly classify prediction readiness. Do not calculate payout sensitivity until the parity gate passes. The earlier next-step note above is superseded by this checkpoint.

## E0039 v3 chronology protocol correction — 2026-10-27

- The saved v2 invocation originally stopped at its frozen resource gate. On retry, the same-interpreter gate passed: 50.15 GiB available RAM, 105.91 GiB free disk, 6,206 MiB GPU memory available, and no other Python process using at least 1 GiB. The runner verified 53 frozen file and implementation hashes.
- The retry stopped before fitting at `E0038 clean ID allowlist hash changed`. The v2 protocol value `b92ed75e...` was the SHA-256 of the complete cohort CSV, while the runner compares the SHA-256 of sorted lowercase condition IDs. The IDs in the frozen quality manifest and CSV are an identical 5,604-ID set, with no CSV duplicates; the correct canonical ID hash is `e2946aa8e45c2ed050347e18756408a0175fa0eb9859a120f8df7c173051edda`.
- Versioned [E0039 v3](../configs/research/btc_chronology_reconstruction_20261027_v3.json), SHA-256 `d3a5dd3d916c117e627c95683865a66a3e0685bac7862d901307f92a77060047`, corrects that hash and records v2 as parent. The 5,604 cohort, folds, filters, label rule, trial budgets, candidate procedures and accounting are unchanged. The v2 protocol/report remain preserved.
- Validation: focused E0039 tests 18/18; full `python -m unittest discover -s tests` 729/729 in 48.090 seconds; `py_compile` passed. The v3 identity check verified 53 frozen files and the exact 5,604-ID hash. Tests establish mechanics only.
- The failed retry loaded only clean-whitelist columns after the gate. It did not read model-fit labels, Gamma outcomes, economic source rows, confirmation or holdout rows, and produced no fold fits, official OOF calibration, outer predictions, economic replay or runtime metrics. The filtered development source-row hashes remain pending the frozen runner.

Next resumable step: commit and push the v3 protocol/code/test correction, then rerun the no-argument chronology runner. Repeat the resource gate in that process; proceed F1 through F3 and the shared continuous economic ledger without changing the recipe. After the batch path completes, implement and measure the offline adapter on the frozen 300 windows. Keep T0009 BLOCKED overall until source coverage and readiness/provenance gaps are resolved; T0010 remains deferred.

## E0039 v4 reader correction — 2026-10-27

- The v3 retry passed the same-interpreter gate (50.06 GiB available RAM, 105.91 GiB free disk, RTX 4060 Laptop GPU with 6,453 MiB free, no competing Python process) and verified all 53 pinned files. It computed the four frozen source projection hashes and recorded them in the ignored run manifest, but stopped before F1 because PyArrow rejected the tuple-valued `GAMMA_COLUMNS` passed to `Dataset.to_table`.
- The v3 manifest records zero folds, `confirmation_rows_materialized=0` (no confirmation evaluation output), and zero holdout rows materialized. The official Gamma source projection was read only for its frozen hash; no model fit, confirmation score/selection, OOF prediction, calibration result, outer prediction, or economic result was produced. No holdout row was materialized.
- [E0039 v4](../configs/research/btc_chronology_reconstruction_20261027_v4.json), SHA-256 `6821739db72dec443186f2fdb6b8c99960af4b5ad96310fc500e44bb54cf691e`, converts the unchanged ordered columns to a list and pins the four observed hashes for recomputation before fit. It leaves the E0038 whitelist, source projections, dates, folds, budgets and method unchanged.
- Validation: focused E0039 tests 19/19; full discovery 730/730 in 45.116 seconds; `py_compile` passed. The v4 identity check verified 53 pinned files and all 5,604 whitelist IDs. The PyArrow regression confirms the half-open `[2026-04-15, 2026-07-01)` window.

Next resumable step: commit and push the v4 implementation/protocol, then rerun the exact no-argument runner. Recheck the current resource gate and all four frozen hashes in that process; proceed through F1–F3 and the shared ledger. Implement the offline adapter and measure the frozen 300 windows after the batch path. T0009 remains blocked overall for source coverage and prediction-readiness provenance; T0010 remains deferred.

## E0039 v5 runtime-ledger correction — 2026-10-27

- The v4 retry passed the live gate (50.08 GiB available RAM, 105.90 GiB free disk, 6,414 MiB GPU memory free), verified the four pinned source hashes, and loaded the permitted Gamma/economic source projections. It failed before F1 selection because `_start_runtime_ledger` attempted to create a set containing a dictionary. The run manifest records zero folds, zero confirmation evaluation output, and zero holdout rows materialized.
- No model fit, confirmation scoring, OOF prediction, calibration output, outer prediction, or economic replay was produced. The failure and resources are recorded in the [v4 execution report](../reports/btc_preopen/btc_chronology_reconstruction_20261027_v4.md). The frozen data projections and source identities remain unchanged.
- [E0039 v5](../configs/research/btc_chronology_reconstruction_20261027_v5.json), SHA-256 `7ff752eaef17774725349d2f4a8d5cd7cb456ebecb575969bf8eb5c65279fcb9`, fixes empty-ledger initialization and adds a focused regression. Validation: 20/20 E0039 tests; full discovery 731/731 in 66.208 seconds; `py_compile` passed. V5 identity verified 53 pinned files and the 5,604-ID whitelist; it retains the four verified source hashes.

Next resumable step: commit and push v5, then run the exact no-argument runner. It must repeat the resource gate and source-hash checks, then complete F1–F3 and the shared continuous ledger. After the batch path, implement and measure the offline adapter on the frozen 300 windows. T0009 remains blocked overall; T0010 remains deferred.

## E0039 v5 execution and v6 fold-state path correction — 2026-10-27

- The v5 exact runner passed the in-run resource gate (49.15 GiB available RAM, 105.90 GiB free disk, 6,393 MiB free VRAM), verified all four pinned source projection hashes, and entered F1. Indicator selection completed in 289.8 seconds; reaction-profile tuning completed all 96 trials (84 complete, 12 pruned); volume-profile tuning completed 96/96. No tuning trial errored.
- F1 then failed in `final_feature_dataset`: `resolve_volume_profile_modeling_state_path` could not derive symbol/interval from `fold_20260415_20260501.csv`. The dataset settings already carry `symbol=BTCUSD` and `interval=1m`; v6 passes these as a fallback for both VP and RP state paths when the filename does not encode them. Existing symbol-bearing filenames continue to use the original parser. This changes path identity only, not features, data, budgets, splits, labels, fits, calibration, economics, or accounting.
- The wrapper sampled a 12.346 GiB minimum available system RAM during F1 and a 15.032 GiB runner peak; unrelated-process memory was included in the system minimum. The pre-fit resource gate had passed. The failure artifact is recorded in the [v5 run report](../reports/btc_preopen/btc_chronology_reconstruction_20261027_v5.md) and ignored [run manifest](../data/analysis/polymarket/BTC/btc_chronology_reconstruction_20261027/runs/442a0de18fda1bfa/run_manifest.json).
- No final feature dataset or predictive LightGBM model was produced. No candidate OOF output, official calibration result, outer prediction, or economic replay was produced. Holdout rows materialized: zero. E0037 remains historical `FAILED`; E0038 remains conditional on its 5,604-market clean subset; T0009 remains blocked overall; T0010 remains deferred.
- [E0039 v6](../configs/research/btc_chronology_reconstruction_20261027_v6.json), SHA-256 `2facc83e0b68ae0dc26874ec5dfd85b70559d1fa17a2ec4156744099bd580d3c`, records v5 as its parent. Focused path tests passed 23/23, chronology tests 20/20, full discovery 733/733 in 40.668 seconds, and `py_compile` passed. Read-only identity verification passed for the v5 parent and all 53 pinned implementation/source/config paths. These validate mechanics only.

V6 was committed and pushed before its exact run. The runner passed the gate (51.01 GiB available RAM, 105.90 GiB free disk, 6,375 MiB free VRAM), verified the 5,604 clean-ID identity and four frozen source projection hashes, completed F1 indicators (271.7 seconds), reaction profile (96 trials: 84 complete, 12 pruned), volume profile (96/96), and the 3,098,307-row final dataset (190.7 seconds). It then failed in `causal_candidate_feature_join` because the base Parquet `Opened` column stores UTC-naive strings that were cast directly to `int64`. The ignored manifest records zero completed folds and zero holdout rows. No predictive fit, OOF/calibration result, outer prediction, or economic replay was produced. See the [v6 execution report](../reports/btc_preopen/btc_chronology_reconstruction_20261027_v6.md) and ignored [run manifest](../data/analysis/polymarket/BTC/btc_chronology_reconstruction_20261027/runs/eb07a734607052ac/run_manifest.json).

- [E0039 v7](../configs/research/btc_chronology_reconstruction_20261027_v7.json), SHA-256 `9c6aca98034ca010cda16e326053ce83e2c78dbab0120445be8ec1180392baf6`, records v6 as parent. It parses the canonical timestamp string to nanosecond candle time while preserving typed Arrow timestamps, exact join semantics, and gaps for unmatched rows. The regression reproduced the original failure before the change and passed 1/1 afterward; chronology tests passed 20/20, project-config tests 23/23, full discovery 733/733 in 48.443 seconds, and `py_compile` passed. Read-only identity checks passed for the v6 parent, all 53 pinned implementation/source/config files, three fold boundaries, and four source-hash entries. These validate mechanics only.

Historical next-step note as of 2026-10-27, superseded by the result below: commit and push v7, then run the exact no-argument batch runner and complete F1-F3 before the offline runtime benchmark. Do not use holdout data, acquire sources, or change the research procedure.

## E0039 v7 batch and offline runtime completion — 2026-10-28

- The exact v7 batch command completed all three frozen folds and the shared continuous economics ledger under run identity `508858c48b11b9252e4ec3aa0e7814579f2fe770ef8840e32fd86dca6c6bd8d0`. All 5,604 E0038 allowlisted markets have raw predictions per model; official calibration was available for 5,148/model, with 456/model below the frozen minimum. Holdout and confirmation rows materialized: zero.
- The follow-on offline streaming adapter passed the frozen 300-window sample. It built selected BASE64 and VP/RP features, six Z/V features from local raw Binance archives, memory/ESN PCA8 state, all A/B/C/D fold-local model members, and the frozen calibration or no-fit fallback. Batch caches served only as parity references. Feature, raw probability and calibrated probability differences were within the `2e-6` absolute tolerance.
- Full current decision path over 300 windows: p50 `11.478 ms`, p95 `15.324 ms`, p99 `22.661 ms`, max `112.736 ms`, `0%` over 1,000 ms. Per-fold one-candle updates, inter-window accumulated update cost, and warmup times are in the [v7 execution/runtime report](../reports/btc_preopen/btc_chronology_reconstruction_20261027_v7.md). The large F3 inter-window maximum spans a 27,205-minute gap between frozen sample windows, not a single decision path.
- Focused runtime tests passed 3/3; full discovery passed 736/736 in 46.215 seconds; `py_compile` passed. Runtime benchmark report and latency CSV remain local ignored artifacts under `data/analysis/polymarket/BTC/btc_chronology_reconstruction_20261027/runs/508858c48b11b925/runtime_benchmark/`.
- The offline timing does not establish historical T-59 readiness or production operation. E0037's saved T-60 parity gate remains `FAILED`; source coverage and historical prediction-ready timestamps remain incomplete, so T0009 remains BLOCKED and T0010 remains deferred.

## E0041 v2 wznowienie po selekcji - 2026-10-28

- Run 189049366841f6d025e3d9b080bb69dd0e441bb5638e451708f27c0635754c44 pozostaje aktywnym checkpointem. selection_result.json i chronology_selection_result.json sa zgodne z hashami. Checkpoint zawiera dokladnie 64 unikalne uporzadkowane cechy bazowe, po nich szesc zamrozonych taker_Z/V i 70 kolumn bazowych. Ogolne recommended_k=256/best_k=320 nie jest required_selected_feature_count=64. Zamrozony D to BASE70+memory PCA8+ESN PCA8=86 cech na czlonka.
- Naprawione minimum_successful_trials=5 zgadza sie z v2 i repair logiem. RP ma 96 terminalnych prob: 83 COMPLETE i 13 PRUNED; VP, target weights, feature selection i model tuning sa zakonczone. Selection-only log odnotowal pominiecie ogolnej kalibracji i zewnetrznych predykcji.
- Zweryfikowane hardlinki dwoch historycznych duplikatow developerskich odzyskaly 9 191 477 248 B (8,5602 GiB); D: ma 82,303 GiB wolnego. Sciezki, rozmiary i SHA sa w raporcie E0041 i raporcie storage recovery. Nie ruszano checkpointow E0041, pliku tymczasowego mozliwego checkpointu ani recovery_archive.
- Dokladny no-argument runner o 2026-10-28T20:56:50.771682Z przeszedl prog dyskowy, ale niezmieniony workload gate zablokowal go przed odczytem wejsc przez aktywny obcy PID 30900 (arbitron collect-betclic, 2,64 GiB w chwili gate). Procesu nie zatrzymano. Gate trwal 0,8948915 s, jest jeszcze niepoliczony i zostanie dodany jeden raz po pozniejszym przejsciu; idle time jest wykluczony. run_identity_sha256=null dla tej proby, holdout rows/predictions zero. Pomiar o 21:02:38Z: 82,265 GiB wolnego i 14,208 GiB working set PID 30900. Pomiar o 21:05:17Z: 76,442 GiB wolnego i 9,761 GiB working set PID 55988. Pomiar o 21:06:47Z: 76,442 GiB wolnego i 24,435 GiB working set PID 27580. Ostatni pomiar o 21:11:54Z: 76,441 GiB wolnego i Python PID 44316/45856 po 0,012 GiB; workload limit jest spełniony, lecz dysk jest 3,559 GiB poniżej progu. Nie powstaly dynamic features, D fit, OOF, Platt ani bundle. evaluation_authorized=false; HOLDOUT_NOT_RUN; E0037 pozostaje FAILED, T0009 BLOCKED, T0046/T0048 nietkniete.


## E0041 update after storage cleanup - 2026-10-28

The local cleanup recovered a measured 13,427,347,456 B (12.505192 GiB) from two completed development-only E0039 join caches and one invalid orphan temporary file. The exact E0041 v2 command then passed the unchanged resource gate (208.89 GiB free on D:) and produced 78,622 development calibration OOF rows, official Platt calibration on 21,951 labels available before the cutoff, and nine hash-verified D models with 86 features each. Packaging failed at `run_btc_D_holdout_preparation_20261028.py:1291` with `KeyError: rows`; calibrator metadata contains `training_rows`, while the packager expects `rows` and `required`. No bundle manifest exists and the frozen runner was not retried. Evaluation authorization remains false; holdout rows read/materialized/predicted are zero. See the [E0041 report](../reports/btc_preopen/btc_D_holdout_preparation_20261028.md) and [storage cleanup report](../reports/btc_preopen/btc_storage_cleanup_20261028.md).

## E0041 no-refit bundle finalization - 2026-10-28

After the packaging defect was repaired in the manifest adapter, the dedicated no-argument finalizer verified and packaged the saved run `189049366841f6d025e3d9b080bb69dd0e441bb5638e451708f27c0635754c44`. The preparation runner was not rerun. The final manifest reports `D_BUNDLE_READY`, nine hash-verified D members (86 features and 3,186,139 training rows each), 78,622 OOF rows, and the existing official Platt calibrator fitted on 21,951 labels, latest release 2026-06-30T23:56:22Z. Its SHA-256 is `7715419ce5efbce8405db861fb3a67c481038c07f11eec019137f14528f0f97d`. Two finalizer runs were idempotent. On 64 deterministic development rows, sidecar and bundle reads matched for all nine members, the uniform 1/9 mean and calibrated probabilities; each maximum absolute difference was 0.0 at 2e-12 tolerance. The parity sample read no labels and was not scored or persisted.

Code/protocol/tests were committed and pushed before finalization as `7b6a1d0`; full discovery passed 779/779 in 56.266 s, focused suites 10/10 and 20/20, with compilation, JSON/hash checks and `git diff --check` passing. The original preparation failure `KeyError: 'rows'` remains in the saved manifest and history, with later completion evidence under a separate finalization field. No retraining, selection, tuning, feature/OOF generation, Platt refit or holdout access occurred. `evaluation_authorized=false`, `activated=false`, `HOLDOUT_NOT_RUN`, holdout reads/predictions zero. E0037 remains FAILED; T0009 remains BLOCKED. See the [E0041 report](../reports/btc_preopen/btc_D_holdout_preparation_20261028.md) and [finalization protocol](../configs/research/btc_D_bundle_finalization_20261028.json).

## E0044 / T0016 E0041 development input generator (2026-10-29)

E0044 is `PARTIAL`. The full safe raw prefix processed 3,186,145 rows through `Opened=2026-06-30T23:57:00Z`; the first excluded `23:58Z` row payload was not read, and the last model feature row was `23:53Z`. Raw flow reconstruction passed all six taker_Z/V columns against 3,198,234 reference rows; all 32 memory/ESN dynamic features passed parity against E0041. The verified final development checkpoint SHA-256 is `54e64361f24b46ca41a7eb33630344b0e7343c4b6223e234c21a18d8bcfcad1c`. BASE64 and the nine D predictions remain blocked because four exact frozen BASE64 columns are absent from the E0041 reference and current RP/VP parameters differ from the frozen E0041 settings. The prediction panel has zero rows; no calibrator fit/refit or evaluation occurred. Full replay: 310.133 seconds, 2.2305 GiB peak RSS, 206.90/206.59 GiB free disk before/after. Fresh-process checkpoint validation: 133.796 seconds, 1.0845 GiB peak RSS, zero dynamic rows reprocessed. Parity CSV statuses: 38 PASS, 1 UNVERIFIED, 1 BLOCKED_BASE64_MISSING. Focused tests passed 8/8; Python compilation, output hash checks, and `git diff --check` passed; full project test discovery was not run. See [E0044 report](../reports/btc_preopen/btc_D_input_generator_development_20261029.md), [run manifest](../reports/btc_preopen/btc_D_input_generator_manifest_20261029.json), [feature contract](../reports/btc_preopen/btc_D_input_generator_feature_contract_20261029.json), and [parity table](../reports/btc_preopen/btc_D_input_generator_parity_20261029.csv). `evaluation_authorized=false`, `activated=false`, `HOLDOUT_NOT_RUN`; no holdout values, predictions, labels, outcomes, payouts, books or economics were read. E0037 remains FAILED, T0009 BLOCKED, T0010 DEFERRED, D0019 ACTIVE; T0046/T0048 remain unchanged.
## E0048 recovered-input audit — 2026-11-03

The audit verified all seven recovered output hashes, schemas, unique calendar keys, UTC ranges, feature order/types, frozen regime counts and one-to-one technical Gamma/PMXT identity joins. The saved terminal checkpoint is at 2,377/2,377 hours with 2,309 available event partitions; the known 68-hour gap remains intact. It affects 1,115 confirmed T-59 windows (816 without entry/freshness and 299 with entry but incomplete history), while two unmatched market identities remain UNKNOWN and separate. The complete E0048 source-only mask contains 17,135 slots, but historical feature receive-time provenance is UNKNOWN for all 28,224, so this is not historical prediction readiness. Two NaNs affect one market slot; other source/no-future flags remain quarantined.

Full saved-product parity against the terminal checkpoint is exact, including nested price/size levels, but it is not independent full-history RAW parity. A separate, preselected five-market source replay matched all ten T-60/T-59 snapshots exactly; it did not cover every market and had no natural event exactly at a cutoff. E0037 T-60 parity remains FAILED and T0009 BLOCKED. Product integrity is PASS in the documented scope, coverage PARTIAL, causality/provenance PARTIAL/UNKNOWN, and performance FAIL against the frozen 14,400-second limit; product completion was at least 342,799.9 seconds after start. Original full-run active time and runner/finalizer exit codes are unrecorded. E0048/T0017 remain PARTIAL and evaluation remains unauthorized/not run. See the [full audit](../reports/btc_preopen/btc_D_recovered_inputs_audit_20261103.md) and [machine-readable manifest](../data/analysis/polymarket/BTC/btc_D_historical_inputs_20261030_v4/recovered_inputs_audit_20261103.json).

## E0050 / T0019 n+ series inventory - 2026-11-22

Development-only support inventory for the separate n+ series study (D0027) is complete: the [support table](../reports/btc_preopen/btc_series_nplus_support_20261122.csv) and [manifest](../reports/btc_preopen/btc_series_nplus_inventory_20261122_manifest.json) were produced by `run_btc_series_nplus_inventory_20261122.py` from [config v1](../configs/research/btc_series_nplus_20261122_v1.json). n=2..7; F1/F2 official positives at n=5 are 299/500 and at n=7 79/105. Empirical prior rates are below 2^(1-n). Holdout rows materialized: 0; no fit. Next resumable step: audit BASE25 field availability on Hyperliquid 1m, pin the TrilevelOptTrader generator revision, and measure one representative generator-fit plus LightGBM-tuning run for a single n/fold to estimate the full campaign cost.

## E0051 / T0020 exact-sequence OHLCV A/B - 2026-11-23

- Audit/exports, development walk-forward (C0/F1/F2) and frozen holdout evaluation completed; see EXPERIMENTS.md E0051 and reports `btc_sequence_ohlcv_*_20261123`. Freeze commit `d5c48bc` precedes the holdout read.
- Main finding: B (proxy long history) slightly improves official log loss in development for every n; on holdout only n=5 is significant and single-price windows favour A. Gains vs uniform are ~0.001-0.003 nats.
- Completed: data audit, label/feature exports, A/B fits, calibration, benchmarks, bootstrap, holdout. Unproven: actual T-60s candle availability (feature_ready_at nominal), per-market settlement rule. Not done: selective 10%/1% comparison is uninformative because OOF thresholds did not transfer.
- Next resumable step: none required for E0051. Possible follow-ups (separate authorization): sequence-tuned generators/selection, recency weighting of proxy rows, and live candle-receipt measurement.

## E0052 / T0021 series-moment selection - 2026-11-23

- Selector, metrics, A/B comparison and feasibility audits completed on development F1/F2; see EXPERIMENTS.md E0052 and `reports/btc_preopen/btc_sequence_signal_selection_20261123*`.
- Holdout labels, predictions and H models not opened.
- Next resumable step: none required. Independent test on a new unseen period only after its boundaries are agreed.

## E0053 / T0022 sequence legs and pre-open entry timing - 2026-11-23

- Pre-registered protocol (07ba712), multi-time PMXT book replay, taker/passive policies, paired bootstrap and rolling feasibility completed on development F1/F2; see EXPERIMENTS.md E0053 and `reports/btc_preopen/btc_sequence_leg_preopen_execution_20261123*`.
- Hour files from 2026-07-01, holdout labels, predictions and H models not opened.
- Next resumable step: none required. A forward test needs documented clocks, own-order fill data, redemption times and agreed unseen boundaries.

## T0026–T0030 / D0033 - Offline checkpoint - 2026-12-16

- The [accepted plan](../TASKS.md#plan-btc-po-nex) preserves expected outcomes from `3a43d0e`. T0026 and T0027 pass synthetic checks. E0053, historical fee rules and runtime artifacts remain unchanged.
- [E0054](../reports/btc_preopen/btc_twap60_design_20261216.md) specifies one proposed TWAP60 comparison. T0028 has a synthetic accounting control only. T0030 remains deferred.
- Validation on Python 3.14.5 covered 13 focused modules with 113 passing tests, 13 passing subtests and three existing pandas deprecation warnings. The isolated test paths supplied websocket-client 1.9.2, tindicators 0.9.12 and polymarket-client 0.24.0. Full suite NOT_VERIFIED_IN_THIS_AUDIT.
- Next evidence needed for T0028 is documented in [E0049](../reports/btc_preopen/btc_D_parity_resume_readiness_control_20261104.md). For E0054, settle provenance, prospective boundaries and collection eligibility before any run. No protected read, training, historical replay, pilot, live configuration change or order.

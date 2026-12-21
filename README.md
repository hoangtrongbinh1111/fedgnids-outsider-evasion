# fedgnids-outsider-evasion

Code for the paper *Inference-time evasion of federated graph neural network intrusion detection and per-silo history-aware defenses*.

The repository studies an outsider who controls a few compromised hosts, but no federated client and no log pipeline, and who injects *covering connections* at inference time so that its malicious edges are scored as benign by a federated graph-based network intrusion detection system (GNIDS). It contains

- the attack (white-box PGD on a relaxed edge mask, a gradient-free greedy search, margin and fan-in variants, transfer from surrogates trained on one silo's logs, a model-free random baseline, and added events on existing connections);
- the defense evaluated in the paper, history-aware aggregation, and its instance **GMed-T**: degree-scaled geometric-median aggregation (`gmedn`) with a plug-in temporal trust weight computed by each silo from its own history;
- the baselines (Soft Median, RUNG, coordinate-wise median, trimmed mean, GNNGuard, GAT, adversarial training, anchored mean), centralized and single-silo detectors, and the analysis scripts used for the tables.

## Relation to ENTENTE

The code builds on the ENTENTE implementation (Xu et al., <https://github.com/uci-dsp-lab/ENTENTE>), which builds on Euler. Its license (BSD 3-Clause) is kept in `LICENSE`. Only the `Euler/` part of ENTENTE is used.

In our runs, three implementation details of the released ENTENTE federated loop biased training away from the protocol described in the ENTENTE paper. They are aligned with the described protocol here (`--fl_fix 1`, the default; `--fl_fix 0` reproduces the released behaviour):

1. clients start the first round from independent random initializations instead of the global model;
2. norm bounding clips the full weight vector instead of the client update;
3. the momentum aggregation gives the first client twice its weight, so the parameters grow by about 1.17x per round and training diverges; the protocol-aligned loop normalizes the aggregation weights.

This comparison is meant to document reproducibility, not to criticize ENTENTE; we will share these observations with the ENTENTE authors.

## Setup

Install the environment of ENTENTE (PyTorch 1.13.1, PyTorch Geometric 2.2.0 and the matching `torch_scatter`/`torch_sparse` wheels), then `pip install -r requirements.txt`. Download the pre-processed OpTC and LANL data released with ENTENTE (<https://zenodo.org/records/16014433>) and place the `data` folder at the repository root. All commands are run from the repository root; outputs go to `Exps/rona/<tag>/`.

## Training

Protocol-aligned federated training, 30 rounds (`--agg gcn` is ENTENTE-GCN, `--agg gmedn` the aggregation of GMed-T). The main OpTC comparison uses seeds 0-9 (`--seed`).

```bash
python Euler/rona_run.py --fed Momentum --agg gcn   --fedT 30 --seed 0 --tag F_entente_gcn_s0
python Euler/rona_run.py --fed Momentum --agg gmedn --fedT 30 --seed 0 --tag F_entente_gmedn_s0
python Euler/rona_run.py --fed FedAvg   --agg gmedn --fedT 30 --fl_fix 0 --seed 0 --tag E0_fedavg_gmedn_s0     # released configuration
python Euler/rona_run.py --fed Momentum --agg gmedn --fedT 30 --arch argus --seed 0 --tag A_gmedn_s0             # four-layer Argus encoder
python Euler/rona_run.py --fed Momentum --agg gmedn --fedT 30 --K 6 --cluster_fname optc_k6.json --seed 0 --tag F_k6_gmedn_s0   # one silo per internal /24 subnet
```

Four-silo partition (`optc_subnet.json`; silo 3 logs every malicious edge): federated, centralized (pooled logs, `--fed None`) and single-silo (`--local_client k`) detectors.

```bash
python Euler/rona_run.py --fed Momentum --K 4 --cluster_fname optc_subnet.json --fedT 30 --agg gmedn --seed 0 --tag F_sub_gmedn_s0
python Euler/rona_run.py --fed None     --K 4 --cluster_fname optc_subnet.json --fedT 30 --agg gmedn --seed 0 --tag C_sub_gmedn_s0
python Euler/rona_run.py --fed None     --K 4 --cluster_fname optc_subnet.json --fedT 30 --agg gmedn --seed 0 --local_client 3 --tag L_sub3_gmedn_s0
```

Training-sensitivity options of `rona_run.py`: `--ew_fix 1` (windows whose event counts have zero or undefined standard deviation give weight 0.5 instead of 0), `--reset_grad 1` (clear gradients after every step), `--fed_gru 1` (a local GRU per client, aggregated like the encoder) and `--local_steps 5`.

## Attacks

`--plugin_trust frozen` adds the temporal trust of GMed-T at test time; budgets are covering edges per malicious edge of the window.

```bash
python Euler/rona_attack.py        --tag F_entente_gcn_s0   --budgets 1 10
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10 --inject_ew 1         # heavy covering edges
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10 --loss cw --kappa 0.5
python Euler/rona_attack_greedy.py --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 10 --suffix _b10           # gradient-free
python Euler/rona_attack_fanin.py  --tag F_entente_gmedn_s0 --plugin_trust frozen                                      # degree-scale attack
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10 --recompute_ew 1      # weights restandardized after injection
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10 --boost 1             # events added to existing connections
python Euler/rona_attack.py        --tag F_entente_gmedn_s0 --plugin_trust frozen --budgets 1 10 --random 1 --cand endpoints   # model-free baseline
python Euler/rona_attack_b.py      --tag F_entente_gcn_s0   --plugin_trust frozen --tau0 0.01 --cap 3 --budgets 1 10   # GCN with a lower trust floor
python Euler/rona_attack_b.py      --tag F_entente_gmedn_s0 --plugin_trust frozen --tau0 0.01 --cap 3 --budgets 1 10   # GMed-T with a lower trust floor
```

`--control src|both|reached` sets which hosts may originate covering edges (sources of malicious edges so far; both endpoints; or current sources plus hosts reached in earlier windows) and `--cand all|endpoints|pool` the candidate destinations. `--random 1` draws the covering edges uniformly from the candidate set without using the model.

On the four-silo partition, `--client k` attacks and scores silo k's view, and `--transfer_from <tag>` replays plans crafted on another model (a surrogate trained on one silo's logs):

```bash
python Euler/rona_attack.py --tag F_sub_gmedn_s0 --plugin_trust frozen --client 3 --budgets 1 10
python Euler/rona_attack.py --tag F_sub_gmedn_s0 --plugin_trust frozen --client 3 --budgets 1 10 --transfer_from L_sub0_gmedn_s0
python Euler/rona_replay.py --tag F_sub_gmedn_s0 --plugin_trust frozen --client 0 --prefix replay_c0 --plans clean   # per-silo clean scores
```

LANL (`rona_lanl.py` documents the data flags):

```bash
python Euler/rona_run_lanl.py   --fed Momentum --agg gmedn --fedT 30 --seed 0 --tag entente_gmedn_s0
python Euler/rona_attack_lanl.py --tag L_entente_gmedn_s0 --plugin_trust frozen --control reached --cand endpoints --budgets 1 5 10
python Euler/rona_attack_greedy_lanl.py --tag L_entente_gmedn_s0 --plugin_trust frozen --control reached --budgets 10 --suffix _b10 --max_pool 512 --cpu 0   # gradient-free
```

Baselines and controls use `rona_run_b.py` / `rona_attack_b.py` with `--agg softmed|rung|rungl1|median|trmean|guardn|gat|gatn|gmednm|gcnanc` (`gmednm`: geometric median started at the weighted mean; `gcnanc`: weighted mean with an up-weighted self loop), and `rona_b_wrap.py Euler/rona_attack_greedy.py ...` for their gradient-free attack. Adversarial training: `rona_run_at.py --agg gcn --at_lam 0.1 --at_steps 5 --at_budget 2`.

`rona_replay.py` re-scores saved plans (`--plans clean <plan.pt> ...`) and writes per-edge scores (`replay_*.npz`) that the analysis scripts read. `rona_qrun.sh` and `rona_qrun2.sh` run job lists (`train`/`job` lines), and `analysis/jobs_*.py` write the job lists of the low-floor, model-free and centralized experiments.

## Attack conditions (reachability, protection, staleness)

`Euler/rona_attack.py` restricts the covering edges the attacker may use. `--reach_frac p` makes each (source, destination) pair reachable with probability p, drawn with a fixed pseudo-random mask whose seed is `--seed`, and `--seg_groups G --seg_cross q` blocks pairs across G groups except for a share q. `--ctrl_silo J --ctrl_n N [--ctrl_pick low|mid|high] [--ctrl_reach 1]` limits the controlled hosts to N hosts of one silo and, with `--ctrl_reach`, to pairs seen before. Defender policies are `--protect_top K` (first-time connections into the K hosts of highest in-degree are refused) and `--protect_mal 1` (the same for the endpoints of all malicious edges, which is an oracle policy). Output files carry the suffixes `_rf<p>`, `_ms<seed>`, `_seg<G>_x<q>`, `_ptop<K>`, `_pmal`, `_cs<J>_n<N>`.

`Euler/rona_pairboot.py` computes the cluster bootstrap over malicious host pairs from `replayrf_*.npz` files (`--prefix replayrf --plan plan_b1 plan_b10`; for GMed-T add `--model F_entente_gmedn_s%d` and the plan names with the `_ptfrozen` suffix). With the environment variables `STALE_DIR` and `STALE_ROUNDS=1,3,5` set during training, `spinup.py` saves the global model after those rounds, and `Euler/rona_stale_make.py --tag <tag>` turns them into tags that `rona_replay.py` can load. `analysis/fig_conditions.py` draws the reachability and protection figure of the paper (run it from the ENTENTE directory).

## Malicious client (insider) experiments

ENTENTE evaluates malicious clients that scale up their updates and replay malicious edges into training. The paper repeats this case with one malicious client of three (client 0). `Euler/rona_make_insider.py` writes the training plan (the 25 malicious host pairs plus trigger edges from each malicious source to two hosts of client 0) and the test trigger plan:

```
python Euler/rona_make_insider.py --client 0 --out_train Exps/plans/insider_c0_train.pt --out_test Exps/plans/insider_c0_trigger.pt
```

`analysis/jobs_insider.py` writes the job lists (`Exps/queue_IA.txt` for ENTENTE-GCN and `Exps/queue_IB.txt` for GMed-T), which run with `bash Euler/rona_qrun.sh Exps/queue_IA.txt IA`. The relevant options of `Euler/rona_run.py` are `--train_inject <plan> --inject_client 0` (only client 0 trains on the plan), `--insider 0 --insider_lambda 10` (the client scales its update before norm bounding) and `--server_agg median` (coordinate-wise median at the server). The runs use `--reset_grad 1 --fed_gru 1`, so the server aggregates and bounds the GRU as well. `analysis/insider_summary.py` prints the table of the paper.

## Analysis scripts

Scripts in `Euler/`:

| Script | Purpose |
|---|---|
| `rona_report.py` | collects `clean.json` and `attack*.json` of all runs into one table (mean and std over seeds) |
| `rona_seed_summary.py` | mean and standard deviation over seeds of the main runs, the trust sensitivity under attack and the single-component controls |
| `rona_bootstrap.py` | crossed seed x host-pair bootstrap intervals (`RONA_SEEDS=0,...,9` selects the seeds) |
| `rona_replay_analysis.py`, `rona_tpr.py` | per-edge analyses of the replays; TPR at fixed FPR of the adversarial-training and GAT baselines |
| `rona_val_trust.py` | validation AP of plug-in trust over a grid of trust floors and saturation counts (label-free selection check) |
| `rona_fed_or.py`, `rona_fed_table.py` | cross-silo detection with per-silo cutoffs and OR fusion (`--prefix F_k6 --views global _c4 _c5` for K=6) |
| `rona_update_stats.py` | client-update statistics seen by the server, with and without injected training edges |
| `rona_time.py` | inference cost of the deployed detector with and without plug-in trust |
| `rona_irls_gap2.py` | distance between the deployed K-step IRLS layer and the exact geometric median |
| `rona_bound_check.py` | numerical check of the bound on the displacement of the median on single target nodes |
| `rona_eval_trust.py`, `rona_novelty_baseline.py` | trust variants and novelty-rule baselines |
| `rona_make_prepos.py`, `rona_make_synth_*.py` | training-time pre-positioned edges; semi-synthetic campaigns |
| `rona_diag_*.py` | validation diagnostics used to set the Soft Median temperature and the RUNG threshold |

Scripts in `analysis/` read `Exps/rona/<tag>/` (set `RONA_EXPS` to use another folder) and are run from the repository root, e.g. `python analysis/optc_replay.py`. `summary_core.py` also provides the helpers (strict-rank TPR at fixed FPR, paired seed-level t-intervals) that several other scripts import.

| Paper table or result | Script(s) |
|---|---|
| Adaptive attack on OpTC (seeds 0-9) | `Euler/rona_seed_summary.py`, `Euler/rona_bootstrap.py` |
| Detection at fixed FPR on OpTC, per-pair and degree strata | `analysis/optc_replay.py`, `analysis/optc_replay_tables.py`, `analysis/novelty_strata.py` |
| Federated, centralized and single-silo detectors (four-silo partition) | `analysis/fed_tables.py`, `analysis/central_rows.py`, `analysis/fed_local_tpr_strict.py`, `analysis/fed_local_summary.py`, `analysis/fed_local_tpr.py` |
| False alarms per silo, per-silo trust history | `analysis/silo_fpr.py`, `analysis/central_share.py`, `analysis/silo_history.py` |
| Model-free baseline, centralized detectors | `analysis/modelfree_central_summary.py` |
| LANL | `analysis/lanl_table.py`, `analysis/lanl_tex.py`, `analysis/summary_core.py` (gradient-free part) |
| Defense variants and trust floors | `analysis/variants_matched.py`, `analysis/trust_floor_head_to_head.py`, `analysis/gcn_trust_floor.py` |
| Argus encoder | `analysis/summary_core.py`, `analysis/argus_tex.py`, `analysis/argus_low_floor.py` |
| Training sensitivity | `analysis/sensitivity.py`, `analysis/tpr_fixed_fpr.py` |
| Recomputed event weights | `analysis/recomputed_weights.py` |
| Location estimators, reproduction of ENTENTE | `Euler/rona_report.py` |
| Malicious client (insider) | `analysis/insider_summary.py`, `analysis/jobs_insider.py` |

## Added in the revised version

The scripts below produce the later results of the paper. They are additive and leave the earlier scripts unchanged.

| Paper result | Script and settings |
|---|---|
| Probation trust (distinct time buckets, default bucket 24 windows, cap 30) | `loaders/rona_hooks.py`, environment variable `ENT_BUCKET=24` |
| Destination reliability for cold victims | `Euler/cold_trust.py` (`COLD_N0`, `COLD_MODE`, `COLD_EST`, `COLD_K0`), `Euler/cold_strat_run.py`, `Euler/rona_attack_lanl_cold.py` |
| Causal attacker that adds fake in-neighbours during deployment, pre-establishment break points | `Euler/rona_causal_preest.py` (`COLD_CAUSAL=1`) |
| Pre-positioned connections in the training windows | `Euler/rona_farm.py`, `Euler/rona_farm_grid.sh`, `Euler/rona_farm_seeds.sh` |
| Semi-synthetic busy-server and stratified campaigns | `Euler/rona_make_synth_busy.py`, `Euler/rona_make_synth_strat.py`, `Euler/rona_strat.py` |
| Certificate and trust-mass analyses | `Euler/rona_certify.py`, `Euler/mass_budget.py` |
| Learned trust and attacker variants tried (not claimed) | `Euler/learned_trust.py`, `Euler/bct_trust.py`, `Euler/rl_attacker.py`, `Euler/cover_aug.py` |
| Cross-silo analyses (alert sharing, history isolation, cover placement) | `Euler/rona_fedresp.py` |
| Stronger PGD (200 steps, restarts) and stealth-penalty sweep against GMed-T | `Euler/rona_attack_strong.py`, `Euler/rona_strong_job.sh`, `Euler/rona_stealth_job.sh`, `Euler/rona_strong_report.py` |
| Paired pair-bootstrap gap, novelty rows N1/N2 and GIDS-Lite stand-in | `Euler/rona_pairgap.py`, `Euler/rona_novelty_rows.py` |
| LANL alerts per hour and precision, trust state size, CPU inference time | `Euler/rona_lanl_alerts.py`, `Euler/rona_trust_state.py`, `Euler/rona_time_cpu.py` |

Shell scripts change to the repository root themselves, so they can be started from any folder. Experiment outputs are written to `Exps/`, which is not part of the repository.

## Files

`rona_selftest.py` checks that the modified encoder reproduces the original GCN layer, and `test_robust_conv_ext.py` tests the baseline aggregators. Files added by this study: the `rona_*` scripts, `analysis/`, `models/robust_conv.py`, `models/robust_conv_ext.py`, `loaders/rona_hooks.py`, `loaders/load_lanl.py`, `optc_subnet.json`, `optc_k6.json` and `test_robust_conv_ext.py`. ENTENTE files that are extended: `loaders/tdata.py` and `models/embedders.py` pass trust weights to the encoder (`embedders.py` also adds the Argus encoder with the same aggregators), and `spinup.py` adds optional extra local steps per round and stops with an error when validation fails, where the released loop ended training silently. All other files under `Euler/` are unchanged from ENTENTE.

## License

BSD 3-Clause; see `LICENSE`.

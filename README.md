# Shared embodied policy experiments

Research implementation testing one shared transformer for worker and supervisor roles with explicit checkpoints. Separate persistent contexts remain part of the intended architecture comparison. Based on `Shared_Embodied_Policy_Research_Guide.pdf`.

## Current status

The latest history-enabled worker passes clean and ambiguous train-reset trials but **fails a valid slip trial even with oracle decisions** ([recovery pilot](artifacts/cup-history-worker-oracle-recovery-pilot.json)). Its audit passes 2,383 consistency checks; this does not establish recovery competence. The full history-equipped systems comparison remains gated. A bounded 100-step worker-only repair completed from the history200 checkpoint, isolating motor learning from auxiliary losses. Dev worker loss rose from 0.12165 to 0.12510, and its [physical recovery pilot](artifacts/cup-history-worker-only-100-recovery-pilot.json) failed all six worker/oracle trials at the 500-step cap, including valid slips. This repair is rejected; the earlier successful two-camera worker remains the control.

The [causal-attention diagnostic](artifacts/semantic-attention-diagnostic.json) completed without recovering reliable semantic answers; restoration preserved the worker output exactly. A separate frozen Qwen3-VL-2B foundation diagnostic gives **16/16 text arithmetic answers**, but only **8/16** on physical questions and arithmetic with image/calibration context, matching black-image controls ([saved-response parser audit](artifacts/qwen-foundation-generated-parser-audit.json)). First-token forced-choice scores missed valid multi-token arithmetic answers; the original and corrected reports are retained. These are development diagnostics, not transfer evidence. The [512-token prompt controls](artifacts/qwen-foundation-prompt-controls-512.json) resolve truncation: text-only, minimal-image, and calibration-text-only arithmetic each pass 16/16; images plus calibration still score 8/16, all B, for real and black images. This foundation remains unqualified for the physical task.

The frozen 4B model now passes arithmetic with brief reasoning and an explicit native-word final answer: **16/16 with image/calibration context and 16/16 text-only**. Physical direction QA remains unqualified: base direction 3/16 with 11/16 parsed answers, device direction 2/16 with 4/16 parsed; 5 and 12 answers respectively hit the 512-token limit. Black-image controls show no accuracy advantage from real images. These are prompt diagnostics, not transfer evidence; image arithmetic has only two unique question strings ([readout summary](artifacts/qwen4b-readout-development-summary.json)).

The [V4 conversion](artifacts/rendered-frame-calibration-v4.json) preserves images and labels while aligning camera and pixel metadata. History-aware on-policy replay extraction added three supervisor examples after fixing the collector manifest's history field compatibility. Its [causal audit](artifacts/cup-history-on-policy-supervisor-replay-causal-audit.json) passes 760 records, 1,850 PNG headers, 4,272 action round-trips, and 730 declared-causal history rows; this does not prove full simulator-state equivalence. Exact job paths and remaining gates are saved in [work status](configs/work_status.json).

A privileged correction teacher now recovers the history worker's actual post-slip state in **254 total steps**, including all 20 released, contact-free settling states ([qualification](artifacts/cup-history-teacher-position-only-qualification.json)). It uses scoped zero rotation corrections while retaining the original physical step cap and success rule; this is a teacher result, not learned-policy recovery. Earlier failed teacher variants remain archived.

Strict action replay reproduced that success and generated **17 causal correction chunks**. Both comparison datasets have 633 total records and **34 training worker examples**: 17 shared original anchors plus 17 corrections or 17 disjoint demonstrations. Their audits pass image headers, 3,280 action round-trips, and declared history causality ([correction audit](artifacts/cup-history-correction-records-audit.json), [demonstration audit](artifacts/cup-history-matched-demo-records-audit.json)). The matched 50-update motor-repair runs completed under a [frozen development protocol](configs/correction_repair_pilot.json). Each passed clean and ambiguous cases but failed both valid-slip cases (4/6 overall). Trace audits passed 2,579 and 1,589 checks. The strict paired comparison rejected an observed NVIDIA A10 versus A10G device-name mismatch, so these remain descriptive outcomes; neither checkpoint qualifies for recovery. Teacher-controller lineage differs between additions, so this does not isolate the causal effect of collecting correction states or qualify deployment RL. A same-runtime, same-GPU original-versus-revised instruction test also failed slip recovery in both variants, with matching initial hashes and passing goal-message trace audits. Goal-conditioned worker training completed 50 updates on the audited instruction-only dataset variant. The same-runtime nine-case evaluation passed clean and ambiguous cases in all variants, but every valid slip failed. The three trace audits passed 6,418 checks; reset hashes match and checkpoint files stayed unchanged ([comparison](artifacts/cup-history-goal-conditioned-nine-case-comparison.json)). The read-only training-row audit found incorrect vertical direction and gripper commands in the first two post-fault examples ([fit audit](artifacts/cup-history-goal-conditioned-worker-fit.json)). The 150-update continuation was interrupted after logs reached update 120; Volume inspection found no final trained checkpoint. The fresh continuation completed all 150 updates with six optimizer/RNG/sampler checkpoints and a client-independent call receipt; a tiny CUDA resume fixture passed. The [predefined training-fit gate](configs/goal_conditioned_fit_continuation.json) failed: correction MAE improved from 0.1101 to 0.0922 but exceeded 0.08; the first post-slip chunk still predicts down instead of up and misses all eight gripper commands. The second chunk passes its declared MAE/gripper thresholds. Held-out worker error rose from 0.1227 to 0.1237. No new physical rollout or checkpoint promotion followed ([fit gate](artifacts/cup-history-goal-conditioned-durable-150-fit-gate.json)).

GPU simulation and model work runs on Modal only. The historical OpenVLA-OFT baseline completed **6/6 fixed-reset episodes** across three LIBERO-Spatial tasks and two resets; task-0/reset-0 produced the same 78-action sequence in two independent cloud runs. These pretrained benchmark results are not new-task generalization or learned-transfer evidence. The historical bowl-to-plate checkpoint-recovery pilot is also retained below.

Current cup work has achieved stable learned placement on the training reset after excluding reset-settle commands from imitation. Controller action bounds are saved and restored with checkpoints. The worker checkpoint `/results/shared-train-1bf1bafed159` placed the cup in **1/1 train** episode at 178 total steps (30 reset-settling, 128 policy, 20 terminal-verification; [train report](artifacts/cup-active-worker-300-stable-train-evaluation.json)); it scored **0/1 dev** ([dev report](artifacts/cup-active-worker-300-dev-evaluation.json)). The joint checkpoint `/results/shared-train-9526123244e6` retained stable train placement at 201 steps. Its supervisor classified **6/6 offline training checkpoint examples correctly** ([joint report](artifacts/cup-active-joint-200-stable-train-evaluation.json)), but failed the runtime checks below. Offline classification does not establish closed-loop competence or generalization. The later 500-step joint checkpoint regressed physically: its development matrix failed train legacy, dev legacy, and dev orbit, each at the 500-step limit; supervisor accuracy on train replay-source examples was **1/4** ([matrix report](artifacts/cup-two-sided-joint-500-worker-matrix.json); [failed train rollout](artifacts/cup-two-sided-500-train-failure.mp4); [contact sheet](artifacts/cup-two-sided-500-train-failure.png)). The rollout shows grasp and carry followed by failed release. Lower training loss did not correspond to improved competence relative to the successful 200-step checkpoint.

The nine-episode checkpoint deployment pilot used the same joint weights on one fixed reset across clean, slip, and ambiguous conditions: worker-only **3/3**, oracle **3/3**, learned checkpoint **0/3** because it remained blocking. This is a bounded development pilot, not a tied/single-context five-arm architecture study. The worker and oracle already succeed in these conditions; learned-supervisor benefit is not shown. See [pilot report](artifacts/cup-joint-checkpoint-nine-episode-pilot.json). The [trace audit](artifacts/cup-joint-checkpoint-artifact-audit.json) passes 1,203 consistency checks, including paired prefixes, valid fault actions, executor gating, and fresh evidence. This is not an independent physics or efficacy test.

The frozen linear supervisor decoder fit 64 training examples on the unchanged `/results/shared-train-9526123244e6` core and worker. Copy, exact worker-output, and reload checks passed; replay accuracy was **4/4** on training examples, dev behavior blocked **12/12**, and ACCEPT was predicted **0/7** on test-named development examples ([probe](artifacts/cup-frozen-supervisor-probe.json)). Its seed-0 and seed-2 pilots each had worker, learned supervisor, and oracle succeed **3/3** in clean, slip, and ambiguous modes. Reset-2 also passed the scripted wrist-visual baseline **3/3**; the combined four-arm audit passed **2,565 checks**. Across modes, steps were 263 clean, 250 slip, and 263 ambiguous, except worker ambiguous at 262. The reset-2 frozen-probe audit passed **1,928 checks** ([pilot](artifacts/cup-frozen-probe-reset2-checkpoint-pilot.json), [audit](artifacts/cup-frozen-probe-reset2-checkpoint-audit.json); [four-arm comparison](artifacts/cup-four-arm-reset2-comparison.json); [scripted baseline](artifacts/cup-scripted-visual-reset2-pilot.json)). Learned inference added 0.270 s in clean and 0.541/0.542 s in slip/ambiguous (two queries, A10). There was no observed gain over worker-only; these same-reset replay evaluations establish no five-arm comparison, private-context benefit, or weight-sharing efficacy.

A four-image actor-history dataset at `/data/cup-6b8251a20073/records.jsonl` contains 757 records and 18/18 oracle episodes in `orbit_external_v2`, with eight history steps. Its audit passed 1,838 PNG headers, 4,272 action round-trips, 727 history rows, 5,672 past commands, and 1,448 distinct history images, including causal metadata ([audit](artifacts/cup-actor-history-collection-audit.json)). The known 200-step checkpoint without history adaptation scored **0/1 train** within 500 steps, so adding history requires adaptation ([check](artifacts/cup-history-unadapted-worker-check.json)). A four-step joint history runtime profile from `/results/shared-train-9526123244e6` to `/results/shared-train-fb10e4a819bb` completed in 11.24 seconds over four updates, with peak memory 19,477,487,104 bytes on A100 40 GB. All roles had gradients across all 32 language blocks; this runtime profile does not establish competence ([report](artifacts/cup-actor-history-runtime-training.json)). The separate 200-step history adaptation at `/results/shared-train-6cd3198aa226` completed; its clean physical check passed the train reset at 411 steps and failed the dev reset at 500, as summarized above. History-aware forward, shared-training, and audit paths are implemented. Private KV caching is incompatible with the pinned bidirectional OFT worker, so the history design uses an explicit bounded observation window.

A separate two-camera unified current-observation probe at `/results/supervisor-probe-1b3efed63e57` got **3/3** on seed-2 physical cases and all five decision labels correct at runtime; the shared core bytes stayed unchanged and joint motor output was exact. Its corrected combined audit passed **3,243 checks** with all 15 episodes successful ([runtime report](artifacts/cup-five-mode-current-observation-runtime.json)). The first audit’s false-positive checker was corrected to require canonical executor state; its report remains preserved as v1. This mode is explicitly current-observation and not memory-equipped, so it is not the guide’s five-arm comparison.

The two-sided collection at `/data/cup-2b2b725e3ec0/records.jsonl` contains 18/18 passing oracle episodes and 158 worker plus 60 supervisor training examples. Its audit checked 757 records, 1,448 PNG headers, and 4,272 action round-trips ([audit report](artifacts/cup-two-sided-collection-audit.json)). The 500-step joint adaptation and physical matrix are complete, with failures recorded above. The 100-step on-policy calibration from `/results/shared-train-9526123244e6` is saved at `/results/shared-train-4c70265bf939` ([training report](artifacts/cup-on-policy-calibration-100-training.json)). Development supervisor loss fell from 1.821 to 1.364, but worker loss rose from 0.1404 to 0.1441 and all seven ACCEPT examples in the test-named development split were predicted VERIFY. Its [nine-case physical pilot](artifacts/cup-on-policy-calibration-100-checkpoint-pilot.json) failed all nine episodes, including worker-only. All three slip interventions were invalid, and the [audit](artifacts/cup-on-policy-calibration-100-checkpoint-audit.json) rejected them; these episodes cannot support recovery conclusions. The earlier successful checkpoint still completes a stable placement in 201 steps on the current A10 runtime ([recheck](artifacts/cup-known-good-current-runtime-check.json)). The frozen-decoder results are reported above; this changes the decision decoder and is not further joint-core training.

The matched 100-step low-learning-rate joint run (1e-5 versus 1e-4; same initial checkpoint, replay data, seed 7, and loss weights) reduced dev worker loss from 0.1404 to 0.1263, but its physical matrix scored **0/3**: the train candidate started too late to finish 20-step terminal verification within 500 steps, and both dev cases failed. The prior worker was retained ([matrix](artifacts/cup-low-lr-100-worker-matrix.json)). On Frame-transfer V3, the classical homography actor baseline failed with large errors ([report](artifacts/calibrated-inverse-baseline.json)). A separate affine V2 diagnostic achieved 2.84/2.87 mm discovery/test error (80/80 within 2 cm) but 23.35 mm dev error (36/80 within 2 cm); it remains unresolved and is not learned-transfer evidence ([report](artifacts/calibrated-inverse-affine-baseline.json)).

The 500-step intact inverse-dynamics pilot (seed 7, 80 training and 80 test examples) took 619.7 s and used 17.77 GB peak CUDA memory. Answer-format QA fell from **50.0% to 47.5%**. Numeric RMSE improved from 49.53 to 36.68 mm on discovery and 48.24 to 38.07 mm on test, but test error remains 3.81 cm. Unrelated arithmetic format-control accuracy stayed at 50% before and after. No language-to-action transfer was evaluated, and the report does not establish physical robot competence ([report](artifacts/transfer-intact-500-competence-pilot.json)). The consistent-pixel inverse baseline on Frame-transfer V3 solved **240/240** transitions within 2 cm, with RMSE 2.60 mm discovery, 2.34 mm dev, and 3.04 mm test; all 80 rows in each split were present. Calibration and query pixel masks were consistent ([report](artifacts/calibrated-inverse-consistent-pixel-baseline.json), checkpoint `/results/calibrated-inverse-dfdfe78264de`). Earlier baseline failures remain historical. V4 calibration metadata repair is complete; see the current status above. This inverse result does not establish neural transfer. The dataset has 840 records and 900 images with independent movements. The corrected 100-step three-arm pilot scored 50% QA in every arm, with no demonstrated numerical competence. Common goal-readout pretraining ran 200 steps and has 12.1 cm held-out RMSE with 50% QA. Language-to-action transfer, repeated seeds, causal interventions, and the full five-arm systems study remain unverified. Latent communication, adaptive depth, and deployment RL remain gated. The earlier 20-step frame pilot (shortcut flaw) and older cup warmup data are diagnostic only.

Durable runs support `--submit-only`: the launcher writes a `.submission.json` receipt and exits. Poll with `python3 scripts/check_modal_job.py <receipt>` to retrieve a completed report using a fresh client. Training writes atomic `resume/step-NNNNNN` checkpoints with a `COMPLETE` marker every 25 updates and before final evaluation. Resume with `--resume-checkpoint /results/<run>/resume/step-NNNNNN`, preserving the original total `--steps`, initial checkpoint, records, seed, learning rate, weights, and archived training source. Data/settings/source mismatches and incomplete checkpoints are rejected. VLM evaluation accepts `--resume-dir /results/<prior-run>` and copies validated completed real/black row pairs into a fresh run. Its 64-row recovery check passed with zero new scoring ([audit](artifacts/qwen4b-durable-recovery-audit.json)); tiny CUDA AdamW/dropout continuation also passed ([fixture](artifacts/training-resume-cuda-smoke.json)).

Run Modal work from archived source snapshots with `--detach`; large remote artifacts and reports are in the `sep-results` Volume. A long-lived local CLI JWT can expire and prevent retrieval even when cloud reports were saved. Recover reports from the Volume before rerunning work.

To reproduce the bounded diagnostics, use immutable source snapshots (all inference and simulation remain remote):

```sh
python3 scripts/run_isolated_research.py --launcher scripts/transfer_foundation.py --job prompt-controls --records /data/rendered-frames-calibrated-e68697a9fcb9/records.jsonl --generation-token-limit 512 --output artifacts/qwen-recheck.json
python3 scripts/rescore_foundation.py artifacts/qwen-foundation-generated-qualification.json --output artifacts/qwen-parser-recheck.json
python3 scripts/run_isolated_research.py --job correction-pilot --pilot-dir /results/cup-checkpoints-85989607cf57 --grasp-tolerance 0.025 --output artifacts/correction-recheck.json
```

The correction pilot tests the privileged teacher at a saved worker fault state; it creates no training records. Existing robot baselines and the original guide's competence gates remain the controls.

## Local verification

```sh
python3 -m unittest discover -s tests -v
python3 scripts/demo_trace.py
```

## Cloud verification

Historical baseline environment and commands are documented here for reproducibility. Commands require network access and an authenticated Modal profile.

```sh
# CPU-only: resolve GitHub commits, license metadata, and model revision.
modal run scripts/cloud_preflight.py --job audit
# Small CUDA matrix multiplication; T4, 120-second function timeout, no retries.
modal run scripts/cloud_preflight.py --job gpu
# Fixed LIBERO reset, repeatability check, PNG and simulator state; no model.
modal run scripts/sim_smoke.py
```

The source audit writes `artifacts/sources.lock.json` locally and in the `sep-results` Modal Volume. Evaluation defaults to the checked-in `configs/sources.lock.json`; the simulator checks out its exact LIBERO commit. To deliberately evaluate another audited lock, set `SEP_LOCK_FILE` to its path. It follows OFT's robosuite 1.4.1 requirement rather than LIBERO's older requirements file. The historical simulator environment is captured in `artifacts/simulator-requirements.freeze.txt`; the image resolves transitive dependencies at build time, so use that snapshot when preparing a fully locked reproduction image. Image builds can exceed function execution timeouts and have separate resource costs.

Remote results stay in `sep-results`; local files contain small reports only. Retrieve a rendered image using the `artifact_path` in the simulator report:

```sh
modal volume get sep-results /sim-smoke-RUN_ID/reset.png artifacts/reset.png
```

Historical cloud validation completed the source audit, Tesla T4 CUDA matrix multiplication, and same-reset repeat-render comparison. Baseline smoke jobs used Python 3.11 with PyTorch 2.2.0, a declared deviation from the OFT reproduction setup. See `artifacts/` for reports.

## Historical baseline gates

1. **Passed:** source audit, CUDA smoke, and fixed-reset rendering on Modal.
2. **Passed:** OFT image on Python 3.11 / PyTorch 2.2.0, with audited Transformers and dlimp commits and the locked model revision. TensorFlow metadata, Accelerate, Hugging Face Hub, and W&B are pinned for the older stack; `pip check` passes. The upstream loader synchronizes its audited modeling code into the local cloud checkpoint, retaining backups of original files.
3. **Passed:** one first rollout, then six fixed-reset episodes, all successful. This is an engineering pilot, not a reproduction of the full published benchmark. No default 500-trial evaluation was launched.
4. The custom cup-to-tray simulator and clean/slip/ambiguous interventions are implemented and exercised in the reports below.
5. Executor integration, shared-core training, and checkpoint tests are implemented; learned supervisor competence is not established.
6. Matched five-arm system comparisons and independent-copy controls remain unverified.
7. Repeated-seed transfer contrasts and held-out causal interventions remain unverified.

`configs/baseline.json` records pilot conditions. Twenty resets per condition is an initial variance pilot, not a final sample-size justification. Declare a useful effect threshold and uncertainty rule before final evaluation.

## Reuse evidence

Primary sources were inspected for relevance and available artifacts; their published performance has not been independently reproduced here.

| Component | Source | Intended use |
|---|---|---|
| OFT | https://github.com/moojink/openvla-oft | Model, action decoding, LIBERO evaluation |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | Tasks, reset states, offscreen environment |
| ECoT | https://github.com/MichalZawalski/embodied-CoT | Mixed reasoning/actions and execution comparisons |
| OneTwoVLA | https://github.com/Fanqi-Lin/OneTwoVLA | Required unified reasoning/action baseline |
| RT-H | https://rt-hierarchy.github.io/ | Shared-model hierarchical formulation |
| GaP | https://github.com/graph-robots/graph-as-policy | Optional executor/trace reference; avoid replacing learned worker with scripted skills in the main comparison |
| GenieReasoner | https://arxiv.org/html/2512.24125v1 | Table III transfer caveat |
| ERIQ | https://github.com/GenieReasoner/ERIQ | External reasoning evaluation |
| MoLe-VLA | https://github.com/RoyZry98/MoLe-VLA-Pytorch/ | Later layer-skipping comparison |

Check code, weights, and dataset licenses separately before adopting artifacts; repository license metadata alone does not cover all three.

## Pretrained baseline commands

```sh
# CPU download into the persistent sep-model-cache Volume (~16 GB).
modal run scripts/policy_eval.py --job download
# One fixed-reset episode on L40S.
modal run scripts/policy_eval.py --job evaluate --tasks 0 --resets 0
# Small six-episode evaluation.
modal run scripts/policy_eval.py --job evaluate --tasks 0,1,2 --resets 0,1
# Analytic fixtures only; does not train or load an ML model.
python3 scripts/generate_frame_data.py
```

Remote jobs have no automatic retries and no continuously serving endpoint. The model cache is retained for reuse. The first model image build installs all upstream dependencies on Modal; the local source tree stays lightweight.

To retrieve a run directory, create the destination before invoking this Modal CLI version:

```sh
mkdir -p artifacts/runs
modal volume get sep-results /baseline-feed7bb9cf0b artifacts/runs
```

## Checkpoint recovery pilot results

| Condition | Completed | Physical steps by reset | Oracle decisions |
|---|---:|---|---|
| Worker only, clean | 2/2 | 78, 77 | none |
| Oracle checkpoint, clean | 2/2 | 78, 77 | accept each lift |
| Worker only, forced drop | 2/2 | 104, 110 | none |
| Oracle checkpoint, forced drop | 2/2 | 104, 105 | revise after drop, accept after regrasp |

Run this bounded matrix with:

```sh
modal run scripts/policy_eval.py --job pilot --tasks 0 --resets 0,1
python3 scripts/audit_results.py
```

The pilot uses existing LIBERO task 0 (bowl-to-plate), not a custom cup-to-tray environment. The evaluator triggers after the gripper descends 10 cm then rises 3.5 cm from its minimum. A forced drop overrides the controller with ten open-gripper steps, at the same physical step in both arms. Both comparators refresh their observations at the lift event. The oracle alone reads object state, requires the bowl to be 2 cm above its initial height and within 12 cm of the gripper, and either accepts or clears stale queued policy actions via a subgoal revision. A revision retains the original task language. Recovery verification re-arms after a 2 cm descent and 3.5 cm rise; at most three checks are allowed. The injected steps count toward the 220-step horizon.

This validates the executor's connection to a real learned worker, including revision and later acceptance. It does **not** train a supervisor or establish a benefit from sharing weights. The worker already recovers without the oracle on these two resets, so there is no observed success-rate advantage here. The small step differences do not establish an efficiency benefit. Ground-truth checks do not estimate learned-supervisor inference cost, and synchronous simulation pauses physical progression during verification.

The first exploratory matrix exposed re-arm and observation-matching issues. Its summary remains in `artifacts/pilot-debug-v1/`; the table above uses the corrected matrix in `artifacts/policy-pilot.json` and its downloaded run artifacts. Do not pool those matrices as independent trials.

Evidence: `artifacts/policy-six-episode-baseline.json`, `artifacts/policy-pilot.json`, `artifacts/repeatability.json`, `artifacts/runs/`, and `artifacts/recovery-contact-sheet.png`. The captured model environment is in `configs/policy-runtime.constraints.txt`; image construction pins critical compatibility dependencies and records its full installed environment, but does not yet consume the captured constraints file automatically.

## Historical bowl-to-plate baseline and checkpoint pilot

The following bowl-to-plate results are the original pretrained baseline, preserved as historical evidence. They use existing LIBERO task 0, not the custom cup-to-tray environment.

## Historical baseline evidence audit

`python3 scripts/audit_results.py` checks physical action counts/indices, finite commands/chunks, image dimensions and video presence, matched initial-state hashes and absolute slip schedules, oracle decisions against recorded geometry, executor transitions, and fresh acceptance evidence. Deliberately missing or stale acceptance evidence was rejected in negative-control checks. Success counts use the simulator-reported terminal outcome; the artifact audit does not constitute an independent physics-based success verifier or a statistical efficacy study.

- [Oracle drop → regrasp → completion video](artifacts/runs/baseline-2ed2e668a517/episodes/task_00_reset_01/rollout.mp4)
- [Recovery contact sheet](artifacts/recovery-contact-sheet.png)
- [Artifact audit](artifacts/evidence-audit.json)
- [Corrected paired pilot matrix](artifacts/policy-pilot.json)

These baseline and bowl-pilot runs are historical. Current training-job state is recorded in `configs/work_status.json`.

## Remaining-plan implementation (in progress)

`configs/work_status.json` records current work. Earlier baseline/pilot sections describe historical runs; the custom-task work below is separate.

The shared 7B OFT runtime trains one LoRA with supervisor, worker, and language-retention losses. The pinned attention fork is bidirectional, so supervised answer tokens never appear in their own prediction inputs. Instrumented replay verifies both roles reach all 32 language-transformer blocks through the same adapter parameter IDs and one deduplicated optimizer. Reloaded action/proprio heads match saved tensors exactly. This four-step replay is a runtime check, not learned competence (`artifacts/research-train-4-seed7.json`, `artifacts/research-audit-training-4-seed7.json`).

The kitchen mug-to-tray scripted oracle completes clean placement (189 steps), a real gripper-opening slip and recovery (257), and masked-checkpoint verification (191). Final clean video shows the mug released inside the tray with an open, contact-free gripper (`artifacts/cup-kitchen-clean-success.mp4`). These use evaluator-only object state. The repaired oracle subsequently passed all nine episodes across train/dev/test layouts. `artifacts/cup-collection-passed.json` records 283 worker chunks and 96 supervisor examples, with only 79 worker chunks and 29 supervisor examples in the training split. Earlier failed collections remain rejected. Fault commands and reset-settle commands are excluded from imitation chunks. Fixed physical bounds replace pretrained quantiles that would clip wrist turns; those scales are saved and restored with the trained artifact. The earlier cup collection audit round-tripped 2,264 controller actions and checked 600 actor-image PNG headers. The current two-sided collection and audit are summarized above.

The corrected 60-scene rendered dataset contains calibrated camera-only and target-only interventions, 64 distinct desired displacements, and decoded PNG hash checks. An initial three-arm, 20-step inverse-dynamics runtime pilot produced 47.5% frame-QA accuracy for intact and passive-pixel supervision, versus 50% for shuffled commands. **Those runs do not support transfer inference:** a later audit found that predicting a missing calibration command admits fixed-set completion without images. `artifacts/transfer-pilot-summary.json` marks them runtime-only. The replacement generator produced 840 records and 900 images with independent prediction movements, separate from the complete calibration history. The trainer rejects the older format. A corrected 100-step three-arm pilot gave 50% QA in every arm; the intact model still had 4.2 cm held-out numeric error. It does not establish numerical competence or positive transfer (`artifacts/transfer-independent-pilot-summary.json`). Calibration explicitly includes observable state, commands, and images; this is not a visual-only condition. Numeric marker inverse dynamics is also distinct from robot imitation.

Commands for bounded cloud work:

```sh
modal run scripts/cup_env_smoke.py --condition clean --family dev
modal run scripts/research.py --job collect --seeds-per-split 1
modal run scripts/research.py --job train --records /data/<passed-cup-collection>/records.jsonl --steps 100
modal run scripts/render_frames.py --scenes 60 --output artifacts/rendered-frames-manifest-v3.json
modal run scripts/research.py --job transfer --records /data/<independent-rendered-dataset>/records.jsonl --steps 100 --arm intact_inverse_dynamics
python3 -m unittest discover -s tests -q
```

Still unverified: a competent learned supervisor; matched five-arm system comparisons and independent-capacity controls; repeated-seed transfer in both directions; measured compute accounting; and held-out causal interventions. Latent communication, adaptive depth, and deployment RL remain conditional on the gates in `configs/research_protocol.json`. Scaffolds and runtime checks do not complete these research milestones.

A pretrained two-camera worker failed the single development-layout clean episode within 500 physical steps (`artifacts/cup-worker-pretrained-baseline.json`); this remains a historical development baseline, not an efficacy comparison. The worker evaluator requires both the BDDL goal and an open gripper. The 500-step two-sided adaptation is complete and failed the physical checks summarized above; consult `configs/work_status.json` for the next frozen-core supervisor diagnostic.

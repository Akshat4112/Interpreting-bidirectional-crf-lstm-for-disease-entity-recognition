# Explainability report acceptance checklist (#40)

**Current state: pending evidence from #37 and #38.** This checklist is a
release gate for the report, not a set of accomplishments. Mark each item only
against a specific verified artifact or exact run receipt. The existing
recognition report remains final independently of these explanation gates.

## Required before reporting a completed NCBI study

- [ ] **Cohort:** All nine predeclared neural model/seed combinations are
  verified originals or independently verified exact-protocol recreations.
  Every chosen bundle is explicitly identified; recreation never claims
  identity with an unavailable original. Cohort selection is frozen before
  explanation measurements.
- [ ] **Data:** Official publisher archive, normalized BIO and split
  fingerprints and document counts match the recognition protocol; dev and
  test are disjoint. No unauthorized source, historical unverified conversion
  or accidental replacement corpus was used.
- [ ] **Implementation:** Relevant CRF marginal, recurrent and transformer
  fixed-window, controls and deterministic target selection tests pass in
  their supported environments. Original predicted label and exact
  unperturbed benchmark context verified, all method applicability recorded.
- [ ] **Freeze:** Exact integrated code commit, clean-tree status, protocol
  manifest digest, environment locks/installed versions, cohort identities,
  target rule, methods, seeds and all evaluation settings logged. Any
  development-only amendment documented before held-out target creation.
- [ ] **Development pilot:** Separate dev-only run complete with all planned
  models/targets/methods, zero setup/method failures, valid score endpoints,
  explicit diagnostics/undefined metrics, measured runtime and output
  provenance. No held-out explanation-informed choices.
- [ ] **Held-out execution:** Deterministically frozen target inventory matches
  observed attempt inventory exactly; each planned seed, supported method,
  LIME repeat and control is accounted for. Original-label replay/parity,
  alignment and finite outputs checked. No missing or duplicated target rows,
  silently substituted samples or synthetic fill values. Required zero-failure
  gate passed. Any incomplete study remains visibly incomplete.
- [ ] **Metrics:** Paired common-target within-checkpoint perturbation AUC,
  random/least-important controls, top-k, agreement/stability and diagnostics
  independently recomputed from actual authorized local outputs, with finite
  and undefined counts. All comparisons retain correct model/seed,
  sign/magnitude and context identities.
- [ ] **Statistics:** Document clustering and paired identity validated;
  report exploratory intervals, not independent samples or unsupported
  causal/statistical superiority. Document counts, model seeds, effect units
  and missing/undefined cases explicit. No arbitrary test-based retuning.
- [ ] **Error analysis and visuals:** Verified aggregate outputs reproduce
  figures using committed analysis scripts. Correct/missed/boundary/spurious/
  matched-negative denominators, sampling caveats and explicit example
  selection reported. No raw unauthorized examples or data leakage.
- [ ] **Report and README consistency:** All numerical claims map to verified
  artifacts; recognition report unchanged, draft status removed only when
  justified. Keep authors, original supervision and the role of new work
  accurately credited. Do not imply clinical validation, peer review or SOTA.
- [ ] **Reproduction and CI:** Exact integrated checkout, local commands,
  input digests, machine/software versions, dependency locks and hosted CI
  status pinned. Run reproduction/smoke from a clean authorized environment,
  not just the previously edited workspace; review complete relevant PRs.
- [ ] **Privacy and rights:** Check actual diffs and staged artifact payloads
  for raw corpus/predictions, per-target attribution arrays, model weights,
  sensitive file paths or environment secrets. Publish reviewed sanitized
  aggregates only under appropriate source/model/license terms.

## Required deliverables in the final report directory

File names may follow the integrated execution tool's conventions; the final
README must provide tested relative links to the actual emitted files, not
placeholder paths. Use explicit `pending` states for unproduced artifacts.

| Required artifact | Acceptance evidence |
| --- | --- |
| Frozen protocol/commands | Committed protocol digest; exact clean code commit and commands for input retrieval, model verification, dev pilot, held-out run and report generation |
| Sanitized cohort receipt | All model/seed identities, original or recreated status, manifest/artifact digests, source and model revision, software, development checkpoint selection and independently verified recognition metrics for recreated bundles |
| Sanitized coverage summary | Candidate/selected/unique-document/target counts, expected versus attempted/scored/failed counts, explicit missing/undefined reasons, local inventory digest and method applicability |
| Sanitized experiments/metrics | Model, trained seed, split, bucket, method/control, measure/unit, denominator, point summary, exploratory paired interval/cluster counts and missingness, linked to exact local raw-output and configuration digests |
| Figure data and rendering scripts | Aggregate source digests and reproducible plots; clear uncertainty, sample counts, effect direction and signed/unsigned distinction |
| Reproducibility receipts | Clean source hash, environment/dependency hashes, command logs stripped of sensitive local paths, test/CI outcomes, integrity hashes and explicit limitations |
| Final Markdown report | Methods, verified results, coverage, limitations and provenance; all referenced artifacts exist; source/citation rights respected |

Keep raw corpus, models, prediction files, target indexes, attribution arrays
and resumes/checkpoints **outside Git** unless separately authorized and
reviewed. Content hashes are useful integrity receipts but do not by themselves
establish artifact safety, rights or proof of training provenance.

## Separate, non-blocking extensions to an initial NCBI-only report

- [ ] GALE (#35/#36): original paper/method specification located; author
  provenance verified; reproduction separately validated under an appropriate
  matched protocol. If unresolved, mark pending and make no GALE result claim.
- [ ] Independent corpus (#39): authorized use confirmed, distinct verified
  dataset and trained checkpoints, frozen split and explanation protocol,
  independent results. If unresolved, explicitly defer generalization.

These open research extensions must remain in the project backlog, even if a
verified limited-scope NCBI-only report eventually passes every primary gate.
A public release/tag or paper submission is **separate owner approval**.

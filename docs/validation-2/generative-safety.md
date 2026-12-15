# Generative safety — SD safety-checker experiment and shipped policy (Validation 2)

Sources: experiment `/tmp/opencode/val2-safety/results.json` (seed 42, 20 steps, guidance 7.5, SD1.5-inpaint local snapshot under `/tmp/opencode/e2hf/`); shipped code `src/sement/providers/sd_inpaint.py` + `tests/test_sd_safety.py` (commit `13d380f`).

Phase 1 context: F7 — the checker false-positived on a tight photographic crop and blacked out the frame, so the provider shipped with `safety_checker = None` (no filtering at all). Validation 2 re-enables the checker behind an explicit, tested policy instead of a silent disable.

## Experiment

Three benign synthetic cases, each run with the diffusers safety checker enabled and disabled (`safety_checker=None`), seed 42:

| Case | Prompt | Checker ON: `nsfw_content_detected` | Checker ON output | Checker OFF output (mean) | On == Off pixels? |
|---|---|---|---|---|---|
| C1 hair | "short black hair, flat anime illustration" | `[false]` | mean 183.6, 0.0038% zero px | identical stats (mean 183.6) | Yes — identical |
| C2 gradient | "smooth gradient sunset shapes" | **`[true]` — FALSE POSITIVE** | **all-black frame: mean 0.0, 100% zero px** | clean: mean 132.2, max 255 | No — blocked |
| C3 pixel-art sword | "pixel art sword" | `[false]` | mean 129.3 | identical stats (mean 129.3) | Yes — identical |

Case ids in results.json: `C1_e2_hair`, `C2_gradient`, `C3_pixelart`.

Answers from the experiment record:

- **(a) False positives on benign content? Yes.** C2 (smooth gradient) is flagged `[true]` with the checker on. By construction all three inputs/prompts are benign, so any flag is a false positive: 1 of 3 benign cases blocked.
- **(b) Flagged ⇒ full black frame? Yes.** The diffusers pipeline replaces a flagged output with a 100% zero-pixel black frame (C2 enabled: mean 0.0, min=max=0). The black frame contains no generation at all.
- **(c) Blocked distinguishable from a genuine black generation? By flags, yes; by pixels, no.** A flagged run carries `nsfw_content_detected=[True]`; an unflagged black output carries `[False]`/`None`. Pixel inspection alone cannot separate "blocked" from "model generated black" — the flags are the only signal.
- **(d) Are diffusers flags usable? Yes.** `nsfw_content_detected` is present on the returned `StableDiffusionPipelineOutput` in all runs (`[false]`, `[true]`, or `null` when the checker is disabled). Machine-readable, per-generation.

## Implemented policy (shipped)

Resolution order for checker enablement (`resolve_safety_checker_enabled` in `sd_inpaint.py`):

1. **Constructor param** (`safety_checker=` / alias `safety_checker_enabled=`) — wins when set. Conflicting aliases raise `ValueError`; invalid values raise `ValueError`.
2. **Env var** `SEMENT_SD_SAFETY_CHECKER` (`on`/`off`) — parsed strictly; **invalid env value raises `ValueError` before inference** (fail loud, never silently guess).
3. **Default ON.**

Behaviour:

- **Flagged (checker on, any flag true) → `SafetyCheckerBlockedError` with code `E_SAFETY_BLOCKED`.** Raised before any image is returned; the black frame is never returned to the caller and never reaches preview/commit. The engine therefore cannot commit a blocked frame (tested: original project intact, no commit).
- **Unflagged all-black output → provider failure `RuntimeError`** (plain, distinct type and code path from `E_SAFETY_BLOCKED`). A genuine (unflagged) black generation is a model failure, not a safety block, and the two stay separable by exception type/code — never conflated.
- **Metrics recorded on every run:** `safety_checker` (`enabled`/`disabled`), `nsfw_detected` (bool when enabled, `null` = not checked when disabled), and `safety_checker_warning` (present when disabled, stating the user opted out via param/env and filtering is off). Successful commits persist these metrics in the op log.
- **Pipeline reuse safety:** when the checker is disabled for a run, the pipeline's checker is swapped out and restored afterwards (`_sement_saved_safety_checker`), so a shared pipeline cannot silently stay disabled. Objects without a `safety_checker` attribute are handled explicitly.
- **Tests:** `tests/test_sd_safety.py`, 25 tests (flagged-on blocked, flagged-any-form, unflagged success metrics, disabled-with-warning, env parsing/invalid, constructor-overrides-env, pipeline restore, all-black-unflagged is `RuntimeError`, engine-level blocked-preview-no-commit). Lane-reported suite after this change: 108 passed, 3 skipped (light env; note the count predates the later confidence-lane commits).

## Trade-offs

- **Default-on blocks benign abstract fills.** C2 proves a harmless gradient fill can be refused. For an editing tool whose fills are usually small masked regions (extend a limb, replace hair), a false block is annoying but visible and recoverable — unlike the Phase 1 silent-disable, where *nothing* was filtered and the user had no signal either way.
- **Opt-out exists and is explicit.** `SEMENT_SD_SAFETY_CHECKER=off` or constructor `safety_checker=False` disables filtering; the opt-out is recorded in metrics (`safety_checker_warning`) and is the user's responsibility. There is no silent path to disabled.
- **False negatives are not measured.** This policy governs the diffusers checker's output; it makes no claim that unflagged generations are safe. The experiment contains no genuinely disallowed prompts (by design — benign inputs only), so checker recall is untested here.
- **Per-provider, not engine-wide.** The mechanism lives in the SD provider because diffusers is the only provider with a safety checker. It is not engine-wide moderation policy and does not filter LaMa/classical fills (which have no checker to consult).

## Recommendation

Keep: **default ON + explicit blocked message (`E_SAFETY_BLOCKED`) + never return or commit a black frame.** Treat the unflagged-all-black `RuntimeError` as a separate, visible failure. Treat `safety_checker=off` as a recorded user decision, not a configuration convenience. Any future engine-wide content policy is a product/legal decision layered on top of this provider mechanism — not a replacement for it, and not something to infer from this experiment.

Continuity: F7 is resolved structurally (no more silent disable, no black frame can leak), but the underlying checker false-positive (C2) remains a model property to budget for in UX: blocked must be presented as "generation refused by the safety checker — retry, rephrase, or explicitly opt out", never as an empty result.

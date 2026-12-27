# Electronic Component Detection with Open-Source VLMs

[简体中文](README.md) · [English](README_EN.md) · [日本語](README_JA.md)

**[Paired Qwen3 experiment with auxiliary component-center supervision](docs/development/center_pair/README.md)**

Both arms used corrected labels, four training families and three validation families. On six previously used development views (583 objects), center supervision increased true positives from 356 to 358 and false positives from 239 to 247. Micro-F1 fell from 60.44% to 60.27%. Three of seven criteria failed. The experiment stopped at seed 17 and the default model remains unchanged.

**[Qwen3 local review on other board designs](docs/development/transfer_check/README.md)**

The isolation screen quarantined 37 candidates. Rate limits prevented photo checks on another 72 IDs, so independent confirmation did not run. On five previously evaluated designs, fresh inference reduced false positives from 33 to 8 but recovered only one component and lost 14 previous hits, all on one board. Micro-F1 fell from 41.96% to 32.38%. The default method is unchanged.

This repository evaluates open-source vision-language models for locating and classifying PCB components. The local workbench supports detection, model comparison and replay of saved predictions.

[Compare the native VLMs, local Qwen3 rechecking and the CPU detector](docs/development/STUDY.md). On six development board images, rechecking and the CPU detector matched 449 and 450 components respectively, including 20 and 1 of the 44 rare components.

**Rare component recovery study complete.** On [five new board designs](docs/development/RECOVERY.md), ten review suggestions recovered one missed rare location but labeled the inductor as a diode. The automatic rule added no boxes across 25 photos. The baseline stays in use.

**Connector negatives and lookalike pairs.** In the [proposal audit](docs/development/GUARD.md), adding 52 connectors reduced rare-class predictions on held-out connector crops from 42 to 2. Adding 85 pairs changed none of the 666 final decisions. The full method gained nothing on three new designs and increased rare-class false positives from 11 to 13 on the DSLR regression set. The default detector stays unchanged.

**Package confusion and transfer.** On [six additional board designs](docs/development/PAIRED.md), adding 212 positive examples yielded 3 of 17 rare components in each run. False positives rose from 7 and 8 to 23 and 32. We kept the default detector.

**Cross-board localization.** On [four additional board designs](docs/development/SPATIAL.md), a detector trained on frozen Qwen3 vision features with 4× tiling found 48 and 44 of 74 components across two seeds. Rare-class hits were 1 and 0 out of 11. YOLO11s remains the default after stronger results on the six DSLR development boards.

**Component packages and board transfer.** In [three matched continuation runs](docs/development/PACKAGE_TRANSFER.md), scale training raised small-object hits from 1 to 65 out of 509 on quarter-sized development images. With automatic scaling on three new designs, false positives fell from 50 to 13, small-object hits from 38 to 37 and rare hits from 4 to 0. The default stays unchanged.

**Cross-design check.** [Six hardware projects](docs/development/OPEN_HARDWARE.md) supplied seven photographed views. On five fronts with complete visible six-class labels, automatic scale selection detected 8/137. Given the annotated locations, the Qwen3 vision readout classified 97/137 correctly, including 0/10 rare components. Defaults are unchanged.

**Small components and transfer.** [Scale, rare classes and two new sources](docs/development/SCALE_TRANSFER.md) show 351/1058 matches after 4× zoom on the earlier external set, up from zero. Automatic scale selection matched 43/708 annotations in mounted-board scenes and 1/200 in video mid-frames. Adding 1,748 training views improved rare hits on fixed proposals from 8 to 10/44 but increased count error. Defaults are unchanged.

**External board checks.** [Two external sources and a rotation ablation](docs/development/EXTERNAL_BOARDS.md) exposed a scale problem. The local YOLO11s missed all 1,058 eligible small components across five image IDs. On PCB-Vision, IC boxes covered 23.14% of labelled IC pixels. A four-view readout improved diode classification on supplied boxes but reduced rare hits on actual development proposals from 8 to 7. The default model stays unchanged.

**Box alignment and uncommon components.** On six previously used development boards, [class-agnostic geometric correction](docs/development/RARE_POSITION.md) with two specialist detector families raised matches at IoU 0.75 from 278 to 414. Capacitors and resistors accounted for 132 of the 136 net gains. Rare-class matches remained at 20/44 at IoU 0.50. Counts stayed fixed. Independent validation on new boards remains open.

## Evaluation scope

The primary comparison covers 583 annotations and 1,536 requests on six FICS-PCB DSLR boards used during development. The original tiled pipeline and the enhanced pipeline are reported separately.

| Pipeline | Micro-F1 |
| --- | ---: |
| Qwen3, native tiles | 16.95% |
| Qwen2, native tiles | 5.78% |
| DeepSeek, native tiles | 0% |
| Qwen3, K11 with candidate verification | 81.49% |

The K11 result covers these six boards. The R191–R194 alternative did not meet the selection criteria. The earlier eight-board study has its own protocol. See the [research summary](docs/RESEARCH_CLOSEOUT.md) and [experiment history](README.md).

## Local workbench

Phase 2 is a research prototype. Scoring on six reviewed windows from two boards gave 39 true positives, 26 false positives and 29 misses (F1 58.65%). A separate crop experiment returned exact counts on 21 of 60 queries. These results apply to the evaluated regions.

[The evaluation service](src/pcb_vlm/evaluation/final_demo_service.py) filters by target class and region, then assigns boxes to annotated windows. The export field `unscored_query_predictions` counts all original predictions excluded from scoring. `outside_eval_windows` counts only boxes that passed the class and region filters but fell outside the windows. Matching uses IoU ≥ 0.50 within the same window.

## Reproduction

Run the scope and application tests from the repository root.

```bash
python -m pytest -q tests/test_round32_scope_validation_and_alignment.py tests/test_phase2_application_contract.py tests/test_phase2_query_scope.py
```

For live inference, supply local images and model weights using the [runtime template](configs/fics_local_runtime.example.yaml). Set the workspace, runtime configuration and results index in a local copy of the [startup template](configs/fics_final_demo.example.json). See the [Chinese guide](README.md) for replay commands, GPU dependencies and archived experiments.

For multi-image COCO files, select an image ID when needed. Without a hash, automatic matching requires the same dimensions and a unique match on the original filename including the extension. The image remains unverified. A board ID alone, a duplicate, unknown or rewritten name, or a generic placeholder requires manual confirmation even with an image ID. Conflicting hashes are rejected. Standalone query scores survive reload and export. Changing the parent annotation, source image or selected ID retires mismatched scores and match details together.

Composite queries use halves of the original image. Requests such as “resistors to the left of a capacitor”, “in the centre”, `outside the left half`, `top third` and `left 25%` require rephrasing. Filtering, counting and scoring normalize label case and whitespace consistently. Query and scoring requests lock the input and shortcuts. Editing a query or submitting an invalid one marks the previous result and pauses exports.

If a saved query’s classes or region cannot be confirmed, the page displays the original job. Run a new query before scoring or exporting JSON or PNG. For single-image VLM filtering (F-V), JSON reports base model calls and filter calls (zero) separately. Detector weights and confidence thresholds are left unset.

For YOLO + Qwen3 queries, JSON reports whether verification was enabled, how many verifier calls the original job made and how many returned boxes were verified. `qwen3_participated` is `false` for zero calls and `null` when a saved job lacks a call count.

In half-image queries, `right-half` and `right half` are equivalent. Rephrase exclusions such as `不计电阻`, `skip resistors` or `non-resistors`, mixed whole-PCB and half-image scopes, or requests that include unsupported classes such as LEDs or batteries. For standard single-class jobs, the target score appears first, followed by the six-class reference for the same annotated area. A legacy filename match without evidence of uniqueness remains in the history unless a hash or manual confirmation establishes the mapping. Recheck the image before using its score.

Scoring requires integer image IDs, an explicit `annotations` array and valid boxes within each image. An empty array means no objects. Invalid submissions leave prior scores intact. Markdown reports identify the scoring scope and window coordinates, with `N/A` for undefined metrics. Class names are trimmed and lowercased before scoring. Omitting both scope fields selects full-image scoring. Misspellings such as `evalScope` and `evalWindows` are rejected.

“Find resistors among all components” selects only resistors. Ambiguous class selections require clarification. Experimental left/right instructions use box centers in the original image, with the midpoint assigned to the right. Strict scoring matches only the requested class in the requested half and counts same-class boxes in the opposite half as false positives. Annotated windows, when supplied, further restrict scoring. Omit `iscrowd` and `ignore` or set both to zero for instance annotations.

Name the target classes in composite queries. Use “count all components in the left half” for all six classes or `除电阻外的所有器件` to exclude resistors. Rephrase unknown targets, unsupported classes such as optocouplers and USB ports, negatives such as “do not count resistors” and rankings such as “the leftmost resistor”.

Single-class inference covers the full image by default. Experimental mode also accepts the left or right half. Requests such as “find resistors and heatsinks” or “find resistors above 10 kΩ” are rejected before queueing. Both single-class inference and composite queries reject ambiguous targets (“find resistors and all components”) and fixed quantities (`find six resistors`). For a composite query, use “find resistors among all components”. Both paths use six broad classes. “电阻器” and “电阻” both mean resistor. Rewrite subtype requests such as “only SMD resistors” or “exclude electrolytic capacitors”. Interpret older single-class scores only for the recorded class and region.

If a saved single-class request cannot be matched to the recorded class and region, the results page, JSON and Markdown summary flag the discrepancy. The single-class score covers only the recorded target within the evaluated annotations. Original predictions are preserved.

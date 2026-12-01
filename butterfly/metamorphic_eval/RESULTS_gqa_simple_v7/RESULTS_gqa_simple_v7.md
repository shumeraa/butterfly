# Metamorphic transformations vs. ViUniT for selecting visual programs (gqa-simple-v7)

## 1. Overview

**Task.** For each GQA question a code LLM (CodeLlama, ViperGPT-style prompt) writes 5 candidate programs. A *selector* must pick one program without seeing the gold answer. We compare selectors by the accuracy of the program they pick.

**What is new in this run.** The programs, the gold labels and the ViUniT scores are the same as in the v5 report (`RESULTS_gqa_simple_v5`). Three things about the metamorphic side changed: (1) the question-only judge that decides which edits apply to a question uses the newest prompt, **gqa-simple-v7** (v5 is frozen in `llm_judge/versions/`); (2) color fill is now applied at **75% strength** (the object is tinted toward the color, keeping its shading) instead of a solid fill; (3) the occlusion code was updated (see Section 4). Nothing from the v5 run was overwritten: v7 data is in `viz_program_eval_600/gqa-simple-v7/`. Section 4 compares the two runs.

**Data.** 601 questions on 581 images, covering 102 GQA question types (about 6 each). Every program was executed on the real image in two separate ways. (1) *Scoring:* its output is compared with the GQA gold answer to give a correct/wrong label. No selector sees this label. (2) *Metamorphic reference:* its output on the unedited image becomes the reference that its answers on edited images are checked against. The gold answer is never used for this, so the metamorphic score measures self-consistency, not correctness. A program that crashes keeps its error (no fallback program), so it counts as wrong.

**Selectors.**
- *random*: pick uniformly.
- *majority vote*: pick the most common program output. Crashed programs never agree with each other.
- *ViUniT*: score each program on 5 unit tests built from text descriptions of imagined images.
- *metamorphic*: run each program on edited versions of the real image (hflip, vflip, grayscale, color fill, object occlusion). A program passes an edit if its new answer matches what its own answer on the original image implies. Each question gets a different set of edits: flips and grayscale apply to any image, but color fill and occlusion need an object in the question that can be found and edited. Questions have 0 to 5 edits (mostly 2 to 3), so scores are shares of different-sized sets.
  - *Usually the answer should not change (invariant).* Flipping an image top-to-bottom should not change the answer to "Is there a car?", so the rule expects the same answer the program gave on the original image.
  - *Sometimes the answer should change, in a predictable way (equivariant).* Flipping an image left-to-right swaps left and right. If a program answered "left" to "Is the cat on the left or right?", it should answer "right" on the flipped image.
  - *Sometimes the answer should change, but we can't say to what.* For "Is the cat on the left of the dog?", a "yes" should become "no" after a flip, but a "no" could stay "no". The rule has nothing to predict, so it is marked `unchecked` and the transformation is skipped. A skipped transformation is left out of the program's score.
  - *Color fill is only used when the judge flags it safe (`FILL_SAFE`, new in v7).* Replacing an object's pixels removes clothing, markings, faces and texture, so v7 only fills when the answer does not depend on such details.
  - *Checking occlusion with Grounding DINO.* To occlude an object, Grounding DINO finds it and its box is painted over. DINO is then run again on the edited image at a lower threshold to confirm the object is gone; leftovers are painted too, for up to two extra rounds. If the object is still detected, the transformation is dropped for that question.
- *oracle*: pick a correct program whenever one exists.
- *combinations*: ViUniT and metamorphic combined as a tie-break, or pooled tests.

**Figure 1. Edits applied to one image.** Question: "Is there a truck in the photograph?" (gold answer: yes). A program that answered "yes" on the original should still answer "yes" after grayscale, flips, or turning the truck red at 75% strength (invariant). After the truck is occluded it should answer "no" (equivariant). The occlusion box is rectangular, so it also hides part of the boat.

![Original image and five edits, each with its expected answer](images/fig1_transformations.png)

**Figure 2. The 75% red fill.** Same image. v5 replaced every pixel of the truck mask with solid red, which erases the window, grille and wheel detail. v7 moves the truck's hue to red and its saturation 75% of the way to the target, so the truck is clearly red but its shading and parts are still visible.

![Original, solid red fill (v5), 75% red fill (v7)](images/fig2_fill_strength.png)

**Metric.** Accuracy of the chosen program. When programs tie for best, the score is the fraction of the tied programs that are correct (equal to picking one at random). 95% CIs are paired bootstrap over questions (5000 resamples).

**Key structure.** The dataset has 601 questions, but the results that matter come from the **344 "mixed" questions**, where at least one of the 5 programs is right and at least one is wrong. This is the same set as in v5. Only there can a selector make a difference. On the other 257 (208 where all 5 programs are wrong, 49 where all 5 are right) every selector gets the same score. Read mixed-subset numbers against random on the same rows (random: 0.455 on mixed vs. 0.342 on all).

## 2. Results

### Table 1. Baselines, ViUniT, metamorphic (accuracy of selected program)

| selector | all (n=601) | mixed (n=344) |
|---|---|---|
| random | 0.342 | 0.455 |
| majority vote | 0.438 | 0.624 |
| ViUniT | 0.448 | 0.640 |
| metamorphic | 0.404 | 0.564 |
| oracle | 0.654 | 1.000 |

Metamorphic beats random by +0.062 on all questions and +0.109 on mixed ones, but it now trails ViUniT by a margin whose CI excludes 0 (−0.044 all, CI [−0.070, −0.017]; −0.076 mixed, CI [−0.122, −0.031]). In v5 the gap was −0.027 (CI included 0) on all questions. ViUniT and majority vote are statistically indistinguishable (−0.010, CI [−0.037, +0.018] for majority vs. ViUniT on all questions).

### Table 2. Combining ViUniT and metamorphic (mixed questions, n=344)

| selector | accuracy | Δ vs ViUniT (95% CI) |
|---|---|---|
| ViUniT | 0.640 | – |
| ViUniT, ties broken by metamorphic | **0.662** | +0.021 [+0.003, +0.040] |
| metamorphic, ties broken by ViUniT | 0.659 | +0.018 [−0.020, +0.055] |
| pooled tests (5 ViUniT + n metamorphic) | 0.652 | +0.011 [−0.019, +0.041] |

*Tie-break.* When several programs get the same top score from one selector, the other selector decides among just those programs. "ViUniT, ties broken by metamorphic" keeps the programs with the best ViUniT score, then picks the one with the best metamorphic score. Remaining ties are broken at random.

Only the ViUniT-first tie-break still beats ViUniT with a CI that excludes 0, and by a smaller margin than in v5. The other two combinations are positive but within noise. The oracle (1.000) leaves a large gap that none of them closes.

## 3. Analysis

### 3.1 Why metamorphic alone trails ViUniT
A metamorphic transformation checks that the answer is *stable*, not that it is *right*. A program that ignores the image and always answers "no" passes every flip and grayscale transformation.
- Programs with a perfect metamorphic score are correct only 44% of the time. Programs scoring below 0.5 are correct 19% of the time.
- Within a question, the chance that a correct program outscores a wrong one is 0.64 for metamorphic against 0.71 for ViUniT and 0.73 for majority vote.

### 3.2 Why combining helps
The two signals are partly independent, and the clearest gain is breaking ties. ViUniT leaves all 5 programs tied on 100 questions. On the 24 of those that are mixed, ViUniT scores 0.48 and metamorphic scores 0.64.

### 3.3 Performance by question type (mixed questions)
Each number is the accuracy of the program that selector picks on that slice; compare with the random column on the same row. The first block splits by gold answer, the second by whether the question mentions "left" or "right". The blocks overlap.

| slice | n | random | ViUniT | metamorphic |
|---|---|---|---|---|
| gold answer = yes | 110 | 0.47 | 0.60 | 0.56 |
| gold answer = no | 129 | 0.48 | 0.66 | 0.61 |
| gold answer is open-ended (a word) | 105 | 0.41 | 0.66 | 0.51 |
| question mentions left/right | 41 | 0.47 | 0.63 | 0.65 |
| question does not mention left/right | 303 | 0.45 | 0.64 | 0.55 |

- Metamorphic trails ViUniT on yes, no and open-ended questions. The open-ended gap is the largest (0.51 vs. 0.66) and is where metamorphic lost the most against v5 (Section 4).
- Left/right is the one slice where metamorphic matches or slightly beats ViUniT (0.65 vs. 0.63, n=41, within noise). Likely reason: horizontal flips are often skipped on these questions, so the score rests on the other edits. Only 28% of left/right questions keep an hflip transformation, against 95% of the rest. This is an explanation I have not tested.

### 3.4 Part of the signal is crash detection
About a third of wrong programs (307 of 937 on mixed questions) crash. A changed image changes whether or not a program crashes, so metamorphic scores can separate those programs easily. On mixed questions where no program crashed (n=147), metamorphic is 0.51, the same as random (0.50), while ViUniT stays at 0.65.

### 3.5 Performance by transform present in the question (mixed questions)

| transform | n | ViUniT | metamorphic |
|---|---|---|---|
| occlude_bbox | 28 | 0.55 | **0.64** |
| fill_color (75%) | 34 | 0.63 | 0.62 |
| hflip / vflip / grayscale | 263–300 | 0.65–0.66 | 0.56–0.57 |

Each row groups the questions that were given that edit. Occlusion is the one edit where metamorphic beats ViUniT (0.64 vs. 0.55), but by less than in v5, because many more questions now have it (28 vs. 12) and the added ones are harder (Section 4). Color fill, flips and grayscale all look about the same.

## 4. Comparison with v5

Both runs use the same 601 questions, the same 344 mixed questions, the same programs and the same ViUniT and majority-vote scores. Only the metamorphic selector changed, so the ViUniT and majority-vote rows are identical by construction.

**What changed between the runs.** (a) Judge prompt v5 → v7: stricter and more specific flags, a new `FILL_SAFE` gate for color fill, and narrower left/right and up/down subtypes (`LR_YN`, `UD_YN`, `FIXED_PAIR`). (b) Fill strength 100% → 75%. (c) Occlusion code: the working tree adds `shape`/`fallback` options and turns the 60% maximum-area cap off by default. I do not know which exact occlusion code produced the v5 edits, and I did not run the options separately. Prompt, fill strength and occlusion therefore changed together, and the totals below cannot be split cleanly between them.

### Table 3. v5 vs. v7 (accuracy of selected program, mixed questions, n=344)

| selector | v5 | v7 | v7 − v5 (95% CI) |
|---|---|---|---|
| ViUniT | 0.640 | 0.640 | 0 (same scores) |
| metamorphic | 0.593 | 0.564 | −0.029 [−0.055, −0.004] |
| ViUniT, ties broken by metamorphic | 0.677 | 0.662 | −0.016 [−0.031, −0.001] |
| metamorphic, ties broken by ViUniT | 0.686 | 0.659 | −0.027 [−0.059, +0.004] |
| pooled tests | 0.684 | 0.652 | −0.032 [−0.060, −0.006] |

On all 601 questions metamorphic goes from 0.421 to 0.404 (−0.017, CI [−0.031, −0.003]). So v7 is a small but real step back for metamorphic alone and for the pooled combination.

### Table 4. How the edit mix changed (all 601 questions)

| edit | v5 | v7 |
|---|---|---|
| hflip | 542 | 528 |
| vflip | 505 | 495 |
| grayscale | 460 | 463 |
| fill_color | 308 | 63 |
| occlude_bbox | 18 | 39 |
| questions with 4–5 edits | 227 | 51 |
| questions with 3 edits | 204 | 320 |
| questions with no edit (scored as random) | 5 | 6 |
| questions with left/right hflip kept | 43% | 28% |

The main shift is that color fill dropped by about 80% (308 → 63), because the `FILL_SAFE` gate rejects any question whose answer could depend on details a fill removes. Occlusion more than doubled (18 → 39). 315 of the 601 questions kept exactly the same edit set (175 of them mixed).

### Where the drop comes from (mixed questions, metamorphic accuracy, v7 − v5)

| subset | n | v7 − v5 (95% CI) |
|---|---|---|
| edit set unchanged | 175 | −0.013 [−0.039, +0.013] |
| edit set changed | 169 | −0.046 [−0.091, −0.003] |
| fill kept in both runs (75% vs. solid) | 32 | −0.093 [−0.215, +0.017] |
| fill dropped in v7 | 144 | −0.016 [−0.063, +0.029] |
| occlusion added in v7 | 17 | +0.055 (0.470 → 0.525, no CI computed) |
| open-ended gold answer | 105 | −0.091 [−0.142, −0.044] |
| left/right question | 41 | +0.022 [−0.063, +0.108] |

- The loss is concentrated in questions whose edit set changed. Where the edit set is unchanged the difference is small and its CI includes 0.
- Among the 32 mixed questions that were filled in both runs, the 75% fill scores lower than the solid fill (0.72 → 0.63), but the CI is wide and includes 0. This run does not show that 75% fill helps or hurts.
- The largest single drop is on open-ended questions (−0.091). I did not trace which edits changed there, so I have no tested explanation.
- Occlusion improved on the questions that gained it, but those questions are harder than the original 12 (v7 metamorphic 0.53 on the 17 added questions, against 0.82 on the original ones). That is why the overall occlusion row in Section 3.5 fell from 0.82 to 0.64.
- ViUniT-first tie-breaking is the most stable combination: it lost only 0.016 against v5 and still beats ViUniT alone.

**Takeaway.** The v7 prompt makes edit selection more conservative. That removes questionable fills but also removes useful edits, and with fewer edits per question the metamorphic score is less informative. The 75% fill itself has too few paired examples (32) to judge. To separate the effects, the next step would be to re-run v5's judge labels with 75% fill, and v7's labels with solid fill.

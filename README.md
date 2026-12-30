# Butterfly

Butterfly helps pick the right program when an LLM writes several to answer the same question about an image. It edits the image in ways that have a predictable effect on the answer, then checks whether each program's answer changes, or stays the same, as it should. These checks are called metamorphic tests.

We built it on [ViUniT](https://github.com/SalesforceAIResearch/visual-unit-testing), which tests programs on synthetic images instead. ViUniT's authors report that about a quarter of those tests are wrong, often because the generated image is missing an object. Butterfly edits the original image, so it doesn't have that problem. The two work best together.

```mermaid
flowchart LR
    Q["Image and<br/>question"] --> P["CodeLlama writes<br/>5 programs"]
    Q --> J["Qwen and a decision table<br/>pick safe edits"]
    J --> E["Edit the<br/>original image"]
    P --> M["Metamorphic<br/>tests"]
    E --> M
    P --> V["ViUniT<br/>tests"]
    M --> S["Combine scores,<br/>pick a program"]
    V --> S
```

By Arvind Srinivasan, Aaron Shumer, Nandita Jayanthi and Jason Chen at The University of Texas at Austin. The full writeup is [here](docs/writeup/butterfly.pdf).

## Example

Take the question "Is there a truck in the photograph?"

![A street photo with a truck and five edits of it, each labelled with the answer a program should give](docs/figures/edits.jpg)

A program that says "yes" to everything passes the first four edits but fails the last one, outlined in blue.

The right answer to an edit depends on the question:

| Question | Edit | Rule |
|---|---|---|
| Is there a truck in the photograph? | Horizontal flip | Answer stays the same |
| Is there a truck in the photograph? | Occlude the truck | Answer becomes "no" |
| Is the truck to the right of the woman? | Horizontal flip | "Yes" becomes "no" |
| What color is the truck? | Fill with red | Answer becomes "red" |
| Is the red truck to the right of the woman? | Grayscale | Unsafe, so we skip it |

## Where ViUniT goes wrong

This is a real case from our experiments. ViUniT writes image captions with expected answers, generates an image for each caption, and runs the programs on them. The question was "Are there any silver cameras?", and the correct answer for the original photo is "no".

![ViUniT's five generated tests, one with a wrong image and one with a wrong expected answer. Program 2 and Program 5 both score 3 out of 5](docs/figures/viunit_failure.jpg)

Two of the five tests, outlined in red, are wrong for different reasons:

- **Wrong image** (second test): the caption asks for a silver camera and "yes" is the right answer to it, but the image generator left the camera out.
- **Wrong expected answer** (third test): the image matches its caption, but the caption only describes jewelry. The LLM that wrote the test should have paired it with "no".

Program 5 correctly says "no" on both and loses points for it. The last test is also debatable, since most of the cameras it shows look black.

Program 2 looks for anything silver and never checks for a camera. It says "yes" every time, and the two bad tests reward it. If they had expected "no", Program 5 would have won 5 to 1.

Butterfly breaks the tie:

![The original photo and three edits. Program 2 still says "yes" after the camera is occluded and scores 2 out of 3. Program 5 scores 3 out of 3](docs/figures/butterfly_fix.jpg)

Butterfly has flaws here too:

- **The occlusion is sloppy.** The rule is right: with every camera covered, the answer should be "no". But Grounding DINO marked far more than the camera, so the boxes hide much of the photo. The test still works here because no camera is left to find, but on another question boxes this big could hide something that matters.
- **Passing doesn't prove much.** Program 3 says "no" to all eight tests and also scores 3/3 here. It loses only because ViUniT gave it 2/5, which is why we combine the two.

We picked this example because it shows the failure clearly. The [results](#results) cover all 601 questions.

## How it works

1. **Flag the question.** Qwen3.8-27B reads only the question, not the image. It names the target object and flags what the answer depends on, such as direction, color, support or text.
2. **Label the edits.** A fixed decision table turns those flags into a label for each edit. *Invariant* means the answer should stay the same, *equivariant* means it should change in a known way, and *unsafe* means we can't tell, so we skip the edit. In early experiments the LLM was less reliable when we asked it for these labels directly.
3. **Edit the image.** Flips and grayscale apply to the whole image. For the object edits, Grounding DINO finds the target, and SAM segments it for the red fill.
4. **Score the programs.** We run each program on the original image and work out what it should say on each edited one. No gold answers are used, so these tests measure consistency, not correctness.

## Results

We tested on 601 GQA questions with five candidate programs each. In 208 of them every program is wrong and in 49 every program is right, so the choice only matters for the other 344, which we call **mixed** questions.

Each number is how often the selected program is correct. When programs tie, we use the fraction of the tied programs that are correct. Intervals are 95% paired bootstrap intervals over questions.

### Combined with ViUniT

| Selector | Accuracy on mixed ↑ | Gain over ViUniT, in points |
|---|---|---|
| **ViUniT alone** | **64.0%** | |
| ViUniT, then metamorphic | 67.7% | +3.7 [1.7, 5.6] |
| Metamorphic, then ViUniT | 68.6% | +4.6 [0.6, 8.2] |
| Pooled | 68.4% | +4.4 [1.1, 7.4] |

- **X, then Y**: X scores the programs, and Y breaks ties for first place.
- **Pooled**: one score over all the ViUniT and metamorphic tests.

All three combinations beat ViUniT, but they are too close to each other to name a winner. Tie-breaking is where the metamorphic tests help most clearly. On the 24 mixed questions where ViUniT scores all five programs the same, they raise accuracy from 48% to 70%.

### On their own

| Selector | All questions ↑ | Mixed ↑ |
|---|---|---|
| Random | 34.2% | 45.5% |
| Majority vote | 43.8% | 62.4% |
| ViUniT | 44.8% | 64.0% |
| Metamorphic | 42.1% | 59.3% |
| Oracle | 65.4% | 100.0% |

- **Majority vote**: picks the most common answer among the five programs.
- **Oracle**: picks a correct program whenever there is one, so it is the upper limit.

Metamorphic tests alone beat random selection but trail ViUniT, because a program can be consistent and still wrong. Programs that passed every metamorphic test were right only 47% of the time. Those that scored below 0.5 were right 12% of the time, so the tests are better at ruling programs out than at finding the right one.

Some of that comes from catching crashes. On the 147 mixed questions where no program crashed, metamorphic tests score 52%, close to random at 50%, while ViUniT scores 65%.

Occlusion looks like the most useful edit. On the 12 mixed questions that had it, metamorphic selection scores 82% and ViUniT 44%, but 12 questions is too few to be sure.

### Are the labels right?

We checked the edit labels by hand on a separate sample of 200 GQA questions. They agreed with the human auditor on 83.5% of questions, and allowed 20% of the edits the auditor called unsafe.

All the results above use version 5 of the question prompt. We later tried stricter prompts, v7 and v7.1, which scored lower. With those, only the ViUniT-first tie-break still clearly beats ViUniT. We compared the prompts on the same 601 questions, so the v5 gains may be a little optimistic.

The detailed reports are in [`RESULTS_gqa_simple_v5`](butterfly/metamorphic_eval/RESULTS_gqa_simple_v5/RESULTS_gqa_simple_v5.md) and [`RESULTS_gqa_simple_v7`](butterfly/metamorphic_eval/RESULTS_gqa_simple_v7/RESULTS_gqa_simple_v7.md).

## Setup

The code is written for the Lonestar6 cluster, and the scripts have its paths and Slurm account built in. The [environment notes](butterfly/environment/README.md) cover the conda environment and models.

To try the image edits on a CPU:

```bash
python -m pip install -r requirements-metamorphic-tests.txt
python -m image_transforms input.png flipped.png apply horizontal_flip
```

To run the evaluation on Lonestar6, from the repository root:

```bash
bash butterfly/pipeline/run_pipeline.sh gqa-simple-v5 --test10   # first 10 questions
bash butterfly/pipeline/run_pipeline.sh gqa-simple-v5            # all 601
```

The pipeline starts from candidate programs and ViUniT scores that we generated earlier. Those are on the cluster, not in this repository. It also won't reproduce the v5 numbers exactly as it stands: the red fill now defaults to 75% strength where v5 used a solid fill (`strength=1.0`), and the occlusion code has changed since.

To test your own questions, follow the [metamorphic test guide](butterfly/metamorphic_tests.md).

## Where things are

| Path | What it holds |
|---|---|
| [`butterfly/llm_judge/`](butterfly/llm_judge/) | Question prompts and the decision table, with older versions in `versions/` |
| [`image_transforms/`](image_transforms/) | The image edits ([reference](docs/image_transforms.md)) |
| [`apply_transformations/`](apply_transformations/) | Turns labels into edited images |
| [`unit_test_generation/metamorphic/`](unit_test_generation/metamorphic/) | Builds the metamorphic tests inside ViUniT's pipeline |
| [`butterfly/metamorphic_eval/`](butterfly/metamorphic_eval/) | Evaluation scripts and results |
| [`experiment/`](experiment/) | Prompt runs and human grading sheets |
| [`docs/viunit.md`](docs/viunit.md) | ViUniT's own setup, config and training docs |

## References

- Panagopoulou et al., *ViUniT: Visual Unit Tests for More Robust Visual Programming*, [arXiv:2412.08859](https://arxiv.org/abs/2412.08859), 2024. Most of the code outside the paths above comes from this project.
- Surís et al., *ViperGPT: Visual Inference via Python Execution for Reasoning*, [arXiv:2303.08128](https://arxiv.org/abs/2303.08128), 2023.
- Chen et al., *Metamorphic Testing: A New Approach for Generating Next Test Cases*, [arXiv:2002.12543](https://arxiv.org/abs/2002.12543), 2020.
- Hudson and Manning, *GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering*, [arXiv:1902.09506](https://arxiv.org/abs/1902.09506), 2019.

We also use [Code Llama](https://arxiv.org/abs/2308.12950), [Qwen3.8](https://qwen.ai/blog?id=qwen3.8), [Grounding DINO](https://arxiv.org/abs/2303.05499) and [SAM](https://arxiv.org/abs/2304.02643). The license is in [`LICENSE.txt`](LICENSE.txt), and ViUniT's ethics and dataset notes are in [`docs/viunit.md`](docs/viunit.md#ethical-considerations).

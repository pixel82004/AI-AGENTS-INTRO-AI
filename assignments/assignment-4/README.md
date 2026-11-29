# Assignment 4: Context and Thinking Tokens in a Small LLM

**Student:** Ethan Bunagan (`pixel82004`)

**Date prepared:** November 29, 2026

**Submission date:** November 29, 2026.

## Notebook

`assignment4.ipynb` contains the Qwen3-0.6B customer-support intent-routing experiments, the implemented TODO functions, saved experiment outputs and plots, and the written responses.

The experiments compare zero-shot and few-shot prompting, a LoRA-fine-tuned router, target-message position in a long inbox, and generation with thinking enabled or disabled.

## Run in Google Colab

1. Open `assignment4.ipynb` from this directory in Google Colab.
2. Select **Runtime → Change runtime type → Python 3 → T4 GPU**.
3. Run the notebook from top to bottom. The setup cell installs `transformers`, `trl`, `peft`, `datasets`, and `accelerate`. Internet access is required to download the public Qwen3-0.6B model and Bitext dataset.
4. Keep the experiment settings unchanged: `SEED = 0`, 10 held-out test messages per intent, the few-shot settings of 0/1/4/16 examples per intent, and LoRA training on 32 examples per intent for 2 epochs.
5. Let fine-tuning finish before the later cells: it creates `router-lora/` in the Colab runtime, which the position and thinking experiments reload.
6. Save the notebook with all outputs and figures after execution. Download the executed `.ipynb` and update this repository copy; saving in Colab alone does not update GitHub.

### Optional dependency repair

If PEFT raises an incompatible-`torchao` error, this notebook does not require that optional quantization package. Run `%pip uninstall -y torchao`, restart the Colab session, and rerun the setup/data/helper cells needed by the training cell. Do not reinstall `torchao` for this unquantized experiment.

## Tests and verification

There is no separate test suite required to run the assignment. **Runtime → Run all** executes the notebook's evaluations, including routing accuracy, JSON validity, prompt and generated-token counts, time per message, few-shot peak GPU memory, and position-effect plots.

The notebook is intended to be reviewed with its saved outputs. Reproducing it requires a GPU runtime; numerical timing and memory measurements can vary with hardware and runtime state. Generated model weights live in the Colab runtime and are not included in the submission directory.

## Assignment and submission instructions

- Assignment: https://aegean.ai/aiml-common/assignments/main/ai-fall-2026/assignment-4
- Submission guide: https://aegean.ai/aiml-common/resources/environment/assignment-submission

Submit the GitHub URL for `assignments/assignment-4/` to the course LMS after the final notebook and this README are available on `main`.

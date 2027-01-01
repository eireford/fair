# Notebooks

For the public dataset [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares). New here? Open the first one.

**Look at the data.** No GPU, no Hugging Face account, nothing to install. The results are already filled in, so they can just be read; to run them, Colab asks for a Google account.

| Notebook | What it does | |
| --- | --- | --- |
| [Start here](../notebooks/1-start-here.ipynb) | A tour: every table, one question with each model's answers, how far models can follow a chain, and a search box for the record of experiments | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/1-start-here.ipynb) |
| [What breaks an answer](../notebooks/2-what-breaks-an-answer.ipynb) | Small changes that should not matter, and which ones change which model's answer. Ends with the broken pairs themselves, to read | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/2-what-breaks-an-answer.ipynb) |
| [What moves a judgement](../notebooks/3-what-moves-a-judgement.ipynb) | Scenes about people, rated from 1 to 5: which facts move which model, and who reads a fact but hardly uses it | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/3-what-moves-a-judgement.ipynb) |

**Add to it.** These load an open model and need a GPU; the free one in Colab is enough for the first three.

| Notebook | What it does | |
| --- | --- | --- |
| [Explore and add](../experiments/explore.ipynb) | Write one-sentence additions to plain scenes, or let a model write them, and see how ratings move. Sends what it finds to the dataset if you choose | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb) |
| [Search, then look inside](../experiments/search.ipynb) | An adaptive search finds where an open model's answers break, and each finding goes straight into the model's layers for the cause. Runs model after model for as long as the session lasts | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/search.ipynb) |
| [One fact through the layers](../experiments/inside.ipynb) | Follows "accidentally" or "deliberately" through a model with a probe and activation patching | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/inside.ipynb) |
| [Larger models](../experiments/larger.ipynb) | The shortcut check and the tracking study on each size of Qwen3 that fits the GPU. Made for a GPU with more memory than the project's PC has | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/larger.ipynb) |

The first three are built by `experiments/make_data_notebooks.py`. Edit that file, not the notebooks.

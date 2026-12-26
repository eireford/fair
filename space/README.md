---
title: Knows or Cares receiver
emoji: 📥
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Takes notebook results for the Knows or Cares dataset
---

# Knows or Cares: the receiver

This small service lets anyone send a notebook's result file to the public dataset
[eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) without a Hugging Face account.
The [example notebook](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb)
uses it in its last cell.

It checks the file (valid JSON in the fixed format, plain words only, size limits) and opens a public pull request
on the dataset. It keeps nothing else: no names, no addresses, no logs of who sent what. It takes at most 6 files
an hour from one sender.

Whatever you send is public, under the dataset's CC BY 4.0 licence. How contributions are used:
[CONTRIBUTING.md](https://github.com/eireford/fair/blob/main/CONTRIBUTING.md). Code: 
[github.com/eireford/fair](https://github.com/eireford/fair), folder `space/`.

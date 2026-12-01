## Finetune GPT-2 Small

`ce_finetune` stores source codes for finetuning.

`data` contains the finetuning dataset and scripts that generate it. 

`runs` contains the finetuning result. Due to space limit, we only uploaded the best model checkpoint (with learning rate 2e-05, at 5620 steps). Please contact the authors to obtain the other checkpoints if you are interested.

`scripts` contains codes for finetuning.

To replicate our findings, install the dependencies in `requirements.txt` in your conda environment and run `python scripts/finetune.py --lr learning_rate` in the conda environment. You can designate the `learning_rate` according to your question. In the paper, we selected from the set $\{1,2,5\}×10^k$, where $k\in \{−6,−5,−4,−3,−2,−1\}$, yielding 18 values from $1×10^{−6}$ to $5×10^{−1}$.

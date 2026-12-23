# %% [markdown]
# # 09 · T4 gates: speculative exactness and GPTQ weight identity
#
# 1. **Exactness (FR-5), GPU 0:** speculative output must equal plain greedy, token for token,
#    over 110 prompts (10 per language) under every cache policy, running past EOS so flushes
#    occur. A PASS allows `COMPRESSED_BLOCK_VERIFIED` to be set for the speed grid.
# 2. **GPTQ weight identity, GPU 1:** the faster GPTQ pass must reproduce the logged audit
#    weights (1.5B, W4 and W3, multilingual, seed 0) bit for bit. Batched Belebele scoring is
#    then compared with the logged item-by-item runs on the same weights (en, th, te).
#
# Run on Kaggle (Save & Run All, T4 x2). **Send back:** both verdicts and the timing line.

# %%
import os
import subprocess
import sys

from whopays.decoding.exactness import run_gate
from whopays.env import results_root
from whopays.gates import require_k1
from whopays.grids import K1_MODEL

require_k1(results_root())
LOG = open("gptq_check.txt", "w")
CHECK = f"{sys.executable} -m whopays.cli gptq-check --model {K1_MODEL} --score-langs en th te"
check = subprocess.Popen(
    f"{CHECK} --weight w4_gptq; a=$?; {CHECK} --weight w3_gptq; exit $((a + $?))", shell=True,
    env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}, stdout=LOG, stderr=subprocess.STDOUT)
gate, state = run_gate(K1_MODEL)
print(gate.to_string(index=False))
print("exactness gate:", state)

# %%
check.wait()
print(open("gptq_check.txt").read()[-6000:])
print("gptq identity:", "PASS" if check.returncode == 0 else "FAIL")

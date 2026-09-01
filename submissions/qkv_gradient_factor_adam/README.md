# QKV gradient-factor Adam

This submission extends row-projected AdamW with factors discovered from the
gradients available to the optimizer. It does not use the hidden pair-token
decomposition or assume any token ID ordering.

The optimizer:

1. identifies query and context embedding rows from nonzero gradients;
2. accumulates soft key evidence from context-key gradient alignment with the
   active query directions;
3. accumulates soft value evidence from context-value gradient alignment with
   the readout directions; and
4. softly moves K/V rows toward the evidence-weighted directions after each
   AdamW update.

A first-step confidence gate applies factor sharing only when both evidence
tables have coherent assignments. On the lower-signal single-query track the
submission remains row-projected AdamW. On models whose parameter shapes do not
match the token-attention architecture it is plain AdamW.

Deterministic local CPU results against the current token-recall benchmark:

| Track | Approved open baseline | This submission | Step reduction |
| --- | ---: | ---: | ---: |
| `single_ar` | 228 | 225 | 1.3% |
| `mqar` | 76 | 32 | 57.9% |

The comparison baseline is `qkv_wcos_etf_adam` from the approved structured
token-recall solution PR. Both tracks target eval accuracy >= 0.99.

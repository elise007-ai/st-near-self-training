| Round | Test | Endpoint | Arm | Comparator | n | Mean difference | CI low | CI high | p_Holm | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | H-R1 | EX | st-sel | st-none | 27 | -0.0025 | -0.0036 | -0.0016 | 1.0000 | not supported |
| R1 | H-R1 | HE | st-sel | st-none | 27 | 0.0009 | -0.0004 | 0.0022 | 0.1666 | not supported |
| R1 | H-R2 | EX | st-sel | st-size | 27 | 0.0078 | 0.0039 | 0.0119 | 0.0010 | supported |
| R1 | H-R2 | HE | st-sel | st-size | 27 | 0.0014 | -0.0011 | 0.0047 | 0.3735 | not supported |
| Stage 0 | H-S0a | EX | st-recall_oracle | st-none | 27 | 0.0273 | 0.0224 | 0.0323 | 0.0000 | supported |
| Stage 0 | H-S0a | HE | st-recall_oracle | st-none | 27 | 0.0137 | 0.0103 | 0.0173 | 0.0000 | supported |
| Stage 0 | H-S0b | EX | st-recall_oracle | teacher | 27 | 0.0126 | 0.0027 | 0.0263 | 0.0319 | supported |
| Stage 0 | H-S0b | HE | st-recall_oracle | teacher | 27 | 0.0060 | -0.0050 | 0.0177 | 0.2730 | not supported |
| Stage 1 | H-S1a | EX | st-band | st-none | 27 | 0.0030 | 0.0016 | 0.0043 | 0.0003 | supported |
| Stage 1 | H-S1a | HE | st-band | st-none | 27 | 0.0001 | -0.0017 | 0.0021 | 0.9529 | not supported |
| Stage 1 | H-S1b | EX | st-acp | st-band | 27 | 0.0010 | -0.0002 | 0.0029 | 0.2435 | not supported |
| Stage 1 | H-S1b | HE | st-acp | st-band | 27 | 0.0007 | -0.0008 | 0.0021 |  | not testable |
| Stage 1 | H-S1c | EX | st-acp | teacher | 27 | -0.0107 | -0.0215 | 0.0041 | 0.9993 | not supported |
| Stage 1 | H-S1c | HE | st-acp | teacher | 27 | -0.0069 | -0.0168 | 0.0047 |  | not testable |
| Stage 2 | H-S2a |  | st-posonly | teacher | 24 | 0.0348 | 0.0206 | 0.0506 | 0.0000 | supported |
| Stage 2 | H-S2b |  | st-posonly | st-none | 24 | 0.0552 | 0.0380 | 0.0729 | 0.0000 | supported |
| Stage 3 | H-S3D | dice | st-posonly | st-none | 25 | -0.0170 | -0.0293 | -0.0068 | 1.0000 | not supported |
| Stage 3 | H-S3N | nsd5 | st-posonly | st-none | 25 | -0.0290 | -0.0442 | -0.0166 | 1.0000 | not supported |
| R4 | H-R4a |  | st-posonly | st-none | 27 | 0.0380 | 0.0216 | 0.0562 | 0.0001 | supported |
| R4 | H-R4b |  | st-posonly | st-band | 27 | 0.0350 | 0.0190 | 0.0529 | 0.0001 | supported |
| R4 | H-R4c |  | st-posonly | teacher | 27 | 0.0232 | 0.0070 | 0.0427 | 0.0262 | supported |
| R4 | H-R4a |  | st-cand | st-none | 27 | 0.0364 | 0.0245 | 0.0490 | 0.0000 | supported |
| R4 | H-R4b |  | st-cand | st-band | 27 | 0.0334 | 0.0224 | 0.0453 | 0.0000 | supported |
| R4 | H-R4c |  | st-cand | teacher | 27 | 0.0217 | 0.0081 | 0.0374 | 0.0262 | supported |
| R5 | H-R5a | dice | st-near | st-none | 19 | 0.0090 | 0.0051 | 0.0128 | 0.0000 | supported |
| R5 | H-R5b | nsd5 | st-near | st-none | 19 | 0.0087 | 0.0044 | 0.0132 | 0.0000 | supported |
| R5 | H-R5c | ap_EX | st-near | teacher | 24 | 0.0207 | 0.0136 | 0.0280 | 0.0000 | supported |
| R6 | H-R6a | per-image EX AP | M (st-near) | teacher | 28 | 0.0320 | 0.0153 | 0.0526 | 0.0032 | supported |
| R6 | H-R6b | per-image EX AP | M (st-near) | st-none | 28 | 0.0117 | 0.0050 | 0.0194 | 0.0104 | supported |
| R6 | H-R6c | per-image EX AP | M (st-near) | B1 | 28 | 0.0462 | 0.0213 | 0.0738 | 0.0104 | supported |
| R6 | H-R6d | per-image EX AP | M (st-near) | B2 | 28 | 0.0155 | 0.0068 | 0.0241 | 0.0024 | supported |
| R6 | H-R6e | per-image EX AP | M (st-near) | B3 | 28 | 0.0093 | 0.0015 | 0.0172 | 0.0104 | supported |
| R6 | H-R6f | per-image EX Dice at own fair t | M (st-near) | teacher | 28 | 0.0183 | -0.0002 | 0.0400 | 0.0785 | not supported |
| R7 | H-R7a | HEI-MED per-image EX AP | st-near | st-rand | 28 | 0.0125 | 0.0063 | 0.0196 | 0.0020 | supported |
| R7 | H-R7b | HEI-MED per-image EX AP | st-near | st-mt | 28 | 0.0299 | 0.0047 | 0.0627 | 0.0496 | supported |
| R7 | H-R7c | vendorA per-case Dice (non-inferiority) | st-near | st-mt | 19 | 0.0111 | 0.0034 | 0.0201 | 0.0000 | supported |

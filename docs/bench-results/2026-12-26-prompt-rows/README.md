# Prompts split by rows on two cards

NemoChonk UD-Q4_K_XL, two RX 7900 XTX, 131072 context. `off*`: PYROCLAST_ROWS=0; `shader*`: PYROCLAST_ROWS_COPY=shader; `engine*`: the default.
Medians of `tools/tp_prefill.py`, tok/s, two launches each:

| Prompt | off | shader | engine |
|---|---:|---:|---:|
| 1K | 3744 / 3728 | 3995 / 4043 | 4139 / 4165 |
| 4.7K | 6590 / 6568 | 7833 / 7808 | 8440 / 8424 |
| 15K | 6751 / 6735 | 8412 / 8374 | 9073 / 9061 |
| 34K | 6375 / 6364 | 7970 / 7961 | 8589 / 8573 |

`chunk_rows` in src/nemochonk/graph.rs. Logits of prompts of 500, 6015 and 19000 tokens equal those of the old path bit for bit.
Costs 113 MiB of VRAM per card. PYROCLAST_ROWS_MIN: shortest chunk (448, also the least it accepts).
Never launch a kernel of many groups that spins on the peer's flag while a send is on the second queue: 384 groups fill the card (see `await_flag`).

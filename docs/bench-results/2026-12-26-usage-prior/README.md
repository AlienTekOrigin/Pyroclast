# NemoChonk TP: busiest experts in VRAM from the start

`src/nemochonk/usage.bin` from upstream e5a30a2 (by CodeXTF2), used as the starting `prior` of the expert cache. `PYROCLAST_USAGE=0` starts as before.
Two RX 7900 XTX, MTP draft, `nemo-tp.sh` defaults, 128K context, Low RAM mode 500, 10,270 of 14,336 experts in VRAM either way.
`ab.py 011001`: one build, three fresh starts of each, eight prompts of 250 tokens at temperature 0, asked twice after each start. Tokens per second, means of three:

| | Off | On | |
| --- | ---: | ---: | ---: |
| First answer | 187.8 | 197.3 | +5% |
| Round 1, all eight | 203.9 | 206.6 | +1.3% |
| Round 2 | 206.7 | 206.8 | 0% |

Every start is in `results.json`. Not measured: long chats, DFlash 2, reading speed.

# Qwen3.8-Flash-Next on two GPUs

A copy of the engine for this one model; NemoChonk has its own in `~/LLM/Pyroclast_TP`. Start: `./qwen-tp.sh`, or "Flash-Next, AtomicChat Q4_K_M" in the LLM engines app.

- Tensor parallel by expert: each GPU owns 256 of the 512 experts of every layer and both work on every token; the partial sums are exchanged through VRAM. The dense parts (4.4 GiB) are on both cards.
- Prompts: the partial sums also go straight from card to card (f16, two uncached VRAM buffers per card), and each card looks up the attention of half of the tokens. `PYROCLAST_TP_PROMPT=host` and `PYROCLAST_LOOK_TP=0` give the old ways back. About 10-25% faster than before.
- Writing: the guess at the next layer's experts is skipped unless experts must come from the SSD, its only reader; 0.9 ms less per pass. Splitting the linear attention between the cards (`PYROCLAST_TP_INBOX=15`) works but gained nothing here, so it is off.
- Drafts: DFlash 2 on both cards, checked token by token, so only the speed changes. `PYROCLAST_DRAFT=off`, `PYROCLAST_BAR` (0.2).
- Pictures: the mmproj is read on the processor for both ranks (`PYROCLAST_EYES_ON=gpu` for the first GPU). The 36 GiB word table stays on the SSD.
- Low RAM mode: 250, 500 or 1,000 experts (`.low-ram-mode`). More would not fit into VRAM beside a context of 131072.
- Off: the MTP draft head of the model itself (its experts have another size; two ranks need one size for all).
- Accuracy: `ep-smoke --ref FILE --out FILE`. Position 42 of the 700-token test text is a near tie: one-GPU runs differ there by a KL of up to 1.0 among themselves, so it exceeds the 0.05 limit without a fault.

# Qwen4's word table on the SSD

22 December 2026, for [issue #29](https://github.com/AlienTekOrigin/Pyroclast/issues/29): Qwen4 on a PC with 16 GB of graphics memory and 32 GB of RAM.

## The idea

Block 1 of Qwen4 looks up the last two and three tokens in a table of 160 million rows. In the 4-bit file it takes 10.7 GiB, a third of all the RAM the model needs,
and in the 8-bit one 20.3 GiB. A token needs 16 rows of 72 bytes (136 in 8 bits). So the table can stay in the file:

- The processor finds the rows of a token by the same sum as the graphics card did, and reads the 4 KiB pages they are in, up to 512 at once.
- A prompt: the reads begin with the chunk, while the card is at block 0, and those of the next chunk while the present one is read.
- Writing: the rows of guessed tokens are read while the draft head goes on guessing. Single tokens are no longer queued ahead of the card, because the processor has
  to know a token before it can fetch its rows.
- 128 MiB of rows read lately stay in RAM. Rows needed twice are read once: of the rows for 8,000 tokens of source code, 61% are different.

## Small PCs, imitated

RX 7900 XTX, WD SN850X (PCIe 4.0), Windows 11, ROCm 10.2, a Ryzen 9 9950X3D with `--threads 8 --simd avx2`. `--card` limits the graphics memory, `--ram 25` is what a PC with
32 GB has left when Windows and other programs take 7 GB. Qwen4 UD-Q4_K_XL unless it says 8-bit; `bench --pp 8000 --tg 256 --rounds 2`, source code as the text, both rounds given.

**These are not real small PCs.** A smaller card also calculates more slowly, and other SSDs read more slowly.

| Card, RAM | Before | Longest chat | Reads | Writes |
| --- | --- | ---: | ---: | ---: |
| 20 GB, 32 GB | 16,384 tokens, reads 6,438 / 6,748, writes 216 / 160 | 421,888 | 6,443 / 6,834 | 284 / 218 |
| 16 GB, 32 GB | does not start | 241,664 | 6,548 / 6,899 | 219 / 150 |
| 12 GB, 32 GB | not tried | 143,360 | 6,517 / 6,792 | 173 / 107 |
| 8 GB, 32 GB, `--reserve 2` | not tried | 45,056 | 5,007 / 5,399 | 132 / 83 |
| 16 GB, 24 GB (`--ram 18`) | not tried | 8,192 | 4,401 / 4,803 | 148 / 115 |
| 24 GB, 32 GB, 8-bit file | not tried | 106,496 | 6,360 / 6,591 | 168 / 122 |

For comparison, a 16 GB card with plenty of RAM: 315,392 tokens, reads 6,932 / 7,171, writes 244 / 148. The second round writes more slowly because experts of the first one
are in graphics memory. With only 22 GiB of RAM to use, a 16 GB card has 90,112 tokens of context, reads 6,418 / 6,640 and writes 197 / 127.

With a **24 GB card and 32 GB of RAM** the 4-bit file ran well before, so nothing changes by itself. `--table disk` is a choice there. An earlier build of the same day, which read
the table at 510,000 instead of about 700,000 rows per second, gave:

| 24 GB card, `--ram 25` | Longest chat | Reads | Writes |
| --- | ---: | ---: | ---: |
| table in RAM | 122,880 | 7,189 / 7,267 | 284 / 238 |
| `--table disk` | 524,288 | 6,173 / 6,727 | 285 / 257 |

`bench.txt` has the output of the runs in the first table.

## The same answers

- `table-test` looks up 4,096 made-up tokens, many of them ends of texts, both ways: the same bits, with both files.
- `same` wrote the same three texts of 200 tokens (temperature 0, 0.7 and 1) with the table in RAM and on the SSD, on the whole card and with `--card 16`.
- `check` passes with both files, the server test (pictures, tools, JSON, long chats side by side) with `--card 16 --ram 25`, `same` also with the RDNA 2 code.
- The GPU code of all other kernels is the same as before, instruction by instruction, and so are the texts of the normal setup, NemoChonk's too.

## The drive

Reading random 4 KiB pages of the table: one at a time 12,000 per second, 64 threads with one each 490,000, 8 threads with 64 each 670,000 to 740,000 within Pyroclast. At the start Pyroclast
measures 4,096 reads. Below 2,000 per second, as on a hard disk, it leaves the table alone.

At first the same reads were 50 times slower for up to two seconds after the start. The reason was the file's header, which was read through the Windows file cache: as long as
the cache has something of a file, unbuffered reads of it wait for each other. So a program that reads the model file at the same time can slow Pyroclast down.

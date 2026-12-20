# Pictures and a very long chat, 2026-12-20

Single measurements by hand, not a benchmark run. Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2,
`NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`, picture reader `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`.

## The picture reader alone (`pyroclast see FILE`, second of two runs)

| Picture | Tokens | Time | Mean error against a float32 reference in numpy |
| --- | ---: | ---: | ---: |
| 90 x 120 | 24 | 133 ms | 4.2e-05 |
| 640 x 480 | 431 | 353 ms | 1.0e-04 |
| 1400 x 1000 | 1,835 | 2,817 ms | 1.4e-04 |

Loading the reader into RAM (once per start) took 1.1 to 1.3 s.

## Through the server (temperature 0)

| Request | Prompt tokens | Read in | Answer |
| --- | ---: | ---: | --- |
| 1400 x 1000 picture: invoice number and total | 1,862 | 3.5 s | right |
| 3000 x 3000 picture (reduced to 1540 x 1540) with 30 numbers: four of them | 3,116 | 7.9 s | right |
| Text of 25,300 lines with three facts hidden near the start, middle and end | 249,554 | 100.9 s | 3 of 3 |
| The same chat continued with the 3000 x 3000 picture: two numbers and two of the facts | 252,807 (249,694 reused) | 9.0 s | right |

In another test the model was asked for the value in one of 25,500 nearly identical lines ("Line 4444: value ...") and gave a wrong number.
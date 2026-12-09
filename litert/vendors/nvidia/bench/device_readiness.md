Each measurement runs as its own fresh process behind a set of checks, and the state before every run is recorded so it can be checked afterwards.

What is done before and between measurements:

- Fresh process per measurement. Each run starts a new CLI or llama-server process and waits for it to exit, so GPU memory is fully released and nothing carries over.
- Cool-down check. Before each run the runner waits until the GPU is at 55 °C or below, polling every 5 seconds for up to 15 minutes.
- No competing work. A run refuses to start if another benchmark process is on the GPU, and jobs run strictly one at a time. Before each batch I also check for stray build or download processes.
- Power state check. Each batch verifies AC power and the Best performance power mode before it starts, and stops if either is wrong.


┌───────────────────────────────────┬───────────────────────────────────────┬───────────────────────────────────────┐
│               Check               │           LiteRT                      │          llama.cpp                    │
├───────────────────────────────────┼───────────────────────────────────────┼───────────────────────────────────────┤
│ Cool-down wait                    │ median 10 s, max 15 s, none timed out │ median 10 s, max 20 s, none timed out │
├───────────────────────────────────┼───────────────────────────────────────┼───────────────────────────────────────┤
│ GPU temperature after cool-down   │ at most 55 °C                         │ at most 55 °C                         │
├───────────────────────────────────┼───────────────────────────────────────┼───────────────────────────────────────┤
│ GPU memory in use before the run  │ 1,124–1,126 MiB                       │ 1,124–1,126 MiB                       │
├───────────────────────────────────┼───────────────────────────────────────┼───────────────────────────────────────┤
│ On AC, Best performance mode      │ all runs                              │ all runs                              │
├───────────────────────────────────┼───────────────────────────────────────┼───────────────────────────────────────┤
│ Another benchmark process present │ never                                 │ never                                 │
└───────────────────────────────────┴───────────────────────────────────────┴───────────────────────────────────────┘

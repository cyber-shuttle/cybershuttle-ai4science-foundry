# Real-Time CEBRA Decoding on Two RGB LEDs

Can CEBRA decode where a rat is from its brain activity in real time, as accurately as it does offline?

Research for Assignments 5–6. Uses the trained models from the CEBRA inference workflow ([PR #40](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/40)). The CEBRA model is not changed. The held-out rat data is streamed one 25 ms sample at a time, and an ESP32 shows the result:

- **LED 1:** true position. **LED 2:** CEBRA's prediction.
- Color = position on the track, brightness = direction.

## Results

| | Real model | Control (shuffled) |
|---|---|---|
| Median position error | 0.077 m | 0.475 m |
| Mean time per sample (limit 25 ms) | 10.8 ms | 10.9 ms |
| Over 25 ms / packet errors | 0 / 0 | 0 / 0 |

Raw results are in `results/`. Videos: [real model](https://drive.google.com/file/d/1XJ-7IaiFgQVZ-BaB2D3zSLyv0N_Fm94h/view?usp=sharing), [control](https://drive.google.com/file/d/1DKRVR2xgo9tMnIqZEHCsWkdzFeWffqCV/view?usp=sharing).

Each prediction is 100 ms behind (`delay_ms` in `run.json`). The offset10 model needs 4 samples after the moment it predicts, so the error is measured against the position 100 ms earlier.

## Files

- `stream/stream_decode.py`: main real-time loop
- `stream/common.py`: loads data and model, encoder, kNN decoder, position to color
- `stream/led_link.py`: sends packets to the ESP32 and checks the replies
- `firmware/cebra_leds/cebra_leds.ino`: ESP32 program that sets the LEDs
- `models/`: trained models from PR #40 (checked by `models/MANIFEST.txt`)
- `results/`: `run.json` from each run

## Setup

The dataset (rat-hippocampus-single-achilles) is downloaded by `setup_local.sh` through the CEBRA library into `data/`. Tested with Python 3.14, CEBRA 0.6.1, CPU only (exact versions in `env/`).

```bash
bash setup_local.sh                      # Python environment + dataset
cd firmware && pio run -t upload         # flash the ESP32 (or Upload in VS Code PlatformIO)
```

Wiring: LED 1 on GPIO 25/26/27, LED 2 on GPIO 32/33/13 (R/G/B), each through a resistor. Common leg to 3V3 (common anode).

## Run

```bash
./run.sh --preview --steps 400                                                            # no hardware
./run.sh --port /dev/ttyUSB0 --ack                                                        # real model
./run.sh --model models/cebra_posdir3_shuffled_split.pt --control --port /dev/ttyUSB0 --ack  # control
```

On Linux, if the port says permission denied: `sudo chmod a+rw /dev/ttyUSB0`.

## Status

Working. Tested end to end with an ESP32 and two LEDs. No sample went over 25 ms and no packets were lost.

## Known limitations

- The rat data is replayed from a file, not recorded live.
- Each prediction is 100 ms behind because of the offset10 window.
- The streaming error has not been compared to the offline error on the same test set.
- One rat and one train/test split only.
- The model is trained ahead of time and never updates.
- The model runs on the laptop. The ESP32 only displays the results.

## Next steps

- Compare streaming error to offline error (`WindowEncoder.embed_all` in `common.py` already does the offline embedding).
- Try models with a smaller window to cut the 100 ms delay.
- Test on the other rats in the CEBRA dataset.
- Run the encoder on the small device instead of the laptop.

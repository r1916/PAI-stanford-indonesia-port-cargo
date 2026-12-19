# Which Indonesian port grows most reliably?

Final project for Stanford's Probability for AI course (December 2026).

I used probability to forecast whether inter-island sea cargo at Indonesia's 5 main ports grows compared with the same month last year. Loaded and unloaded cargo are separate, so there are 10 series.

## Data

BPS-Statistics Indonesia, "Bongkar/Muat Barang Angkutan Laut Antar Pulau di Pelabuhan Utama" (tons), January 2023 to September 2026, accessed 24 November 2026.
Link: https://www.bps.go.id/id/statistics-table/2/NjgjMg==/bongkar-muat-barang-angkutan-laut-antar-pulau-di-pelabuhan-utama.html
Used under the BPS Terms of Use (https://www.bps.go.id/en/term-of-use). See `SOURCES.md`.

Ports: Belawan, Tanjung Priok, Tanjung Perak, Balikpapan, Makassar.

## What I did

- Outcome: did a series grow year on year in a given month (1) or not (0).
- Model 1 (my guess): each series grows with its own chance, with one imagined month of growth and one of decline added.
- Model 3 (main model): logistic regression with a series effect and whether the series grew last month. Parameters found by gradient ascent, with a small pull toward 0.
- Score: log10 likelihood of what actually happened (higher is better).
- Practice exam on the training data first, then a locked test year (October 2025 to September 2026) opened once, on 24 November 2026.
- A forecast for October to December 2026 was saved on 24 November 2026. October 2026 was graded on 19 December 2026 after BPS published it.

## Results in short

- On the locked test year, cargo grew in 73% of port-months. Both models expected about 59%, so both were underconfident.
- Scores on the locked test set (120 outcomes): coin flip -36.12, model 1 -31.85, model 3 -30.99.
- October 2026 is one month and 10 outcomes, so it is a small test, not proof.

The full story is in `writeup/WRITEUP.pdf`. A 59-second video is in `video/`.

## Run the code

```
pip install pandas numpy matplotlib
cd code
python model3_practice.py        # practice exam on training data only
python improvements_practice.py  # improvements checked on the practice months
python open_test_set.py          # opens the locked test set
python forecast_oct_dec_2026.py  # forecast saved on 24 November 2026
python make_figures.py           # rebuilds the two figures
```

Each script needs the CSV files in the same folder. `training_yoy.csv` and `test_yoy.csv` hold the tons, the tons a year earlier, the year-on-year change and the 0/1 outcome for each series and month.

## Folders

- `code/` scripts and input CSVs
- `results/` forecast, October 2026 grading and the two figures
- `writeup/` the 2-page writeup
- `video/`, `thumbnail/` the project video and its thumbnail

## How I used AI

I chose the question, the series, the test set and the models, and wrote the results and how-sure sections of the writeup myself. Claude helped with finding topics, collecting the BPS data, writing the code and figures, trimming the writeup and editing the video. `AI-NOTES.md` is the running log of what the AI did and what I decided.

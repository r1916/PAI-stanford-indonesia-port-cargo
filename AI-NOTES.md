# AI notes

AI tool: Claude (claude.ai, with browser access)

## Choosing the question
- AI: read the final project page and course lesson list; suggested many topic
  ideas using public Indonesian data; checked that each dataset existed;
  laid out options with situation, complication and question.
- Me: chose supply chain, Indonesian public data, then transport; picked
  inter-island sea cargo at 5 main ports; asked for a backing fact for the
  question; chose loaded and unloaded as separate series (10 series).
- Note: while browsing topics, I saw some national transport headlines from
  October 2025 to September 2026 (rail, domestic air, sea, ferries). I did not
  see any port-level cargo results from that period.

## Data
- AI: found the BPS table, checked its layout, then pulled January 2023 to
  September 2025 values through the browser and calculated year-on-year
  growth (training_yoy.csv). While checking the layout, the AI saw some 2026
  figures on screen and did not share them with me.
- Me: started the data in January 2023, the first full year after COVID
  restrictions; kept 3 unusual months (Tanjung Priok unloaded Nov 2024,
  Tanjung Perak unloaded Feb 2025, Belawan loaded Jan 2023) as published.

## Locked test set
- Me: data cut off at September 2026; locked test set is October 2025 to
  September 2026 (120 outcomes), opened once; future forecast for October to
  December 2026.

## Guess
- Me: looked at the training data before setting my guess, and asked the AI
  to set it.
- AI: set each guess with a fixed rule, (months grew + 1) ÷ 23, using only
  training data.

## Model
- AI: offered 4 model options.
- Me: chose model 1 (smoothed growth rate) as my guess, and model 3
  (logistic regression with series, calendar month, and whether it grew last
  month) as my main model.

## Starter bundle
- AI: read the starter bundle and summarized the rules and course words.

## Model code (practice exam)
- Me: asked for the full code.
- AI: wrote model3_practice.py (model 1 and model 3, fitted by gradient
  ascent, scored with log10 likelihood and average gap) and ran it on the
  training data only: fit January 2024 to March 2025, practice April to
  September 2025. January 2024 rows dropped because they have no
  "grew last month".
- Result: model 1 scored higher than model 3 on the practice months.

## Guess (confirmed)
- Me: kept the rule-based guess, (months grew + 1) / 23, and will say in the
  writeup that I set it after looking at the training data, with AI help.

## Model 3 change
- AI: ran model 2, model 3, and model 3 without calendar month on the
  practice months. Models with calendar month were overconfident.
- Me: Removed calendar month from model 3. Main model is now logistic
  regression with series and whether it grew last month.
- Result on practice months: model 3 scored -17.95, model 1 scored -17.99.

## Writeup draft
- Me: asked to add the coin-flip comparison to the writeup.
- AI: created writeup/WRITEUP-DRAFT.md from the course template, filled in
  the decisions made so far, and marked test-dependent parts as PENDING.

## Pull toward 0
- AI: explained the setting and ran model 3 with and without it on the
  practice months (-17.95 with, -18.09 without).
- Me: kept the pull (0.01). Added a plain explanation to the writeup draft.

## Locked test set opened (24 November 2026)
- Me: confirmed the model was final and asked to open the test set.
- AI: pulled October 2025 to September 2026 from BPS, built test_yoy.csv,
  wrote open_test_set.py, refitted both models on all training months, and
  scored the test set once. Added the results table to the writeup draft.
- Result: model 3 -30.99, model 1 -31.85, coin flip -36.12.

## Improvements (after test)
- Me: asked to try 3 improvements, check them on the practice months, and let
  October 2026 be the real test. These ideas came from seeing the test results.
- AI: wrote improvements_practice.py and scored on practice months:
  model 3 -17.95; + all-series share last month -18.37; + last-3-month share
  -17.23; both -17.67; Normal model on growth % -20.07.

## Forecast locked (24 November 2026)
- Me: chose model 3 + improvement 2 (series + share of last 3 months that
  grew) as the improved model, with October 2026 as its real test.
- AI: wrote forecast_oct_dec_2026.py, refitted on January 2024 to September
  2026, forecast October 2026 directly and November to December 2026 by
  simulation, and saved project-notes/forecast_oct_dec_2026.csv.

## What the results mean
- AI: suggested three possible angles.
- Me: drafting this section myself, in my own words.

## How sure are you (written by me)
- AI: listed facts from the results to build on, then checked my numbers.
- Me: wrote the "Was my guess right?" and "How sure can I be?" sections
  myself, in my own words.

## Figures
- Me: asked for figures before trimming.
- AI: made two figures (calibration on the test set, growth share by period)
  with make_figures.py, saved in writeup/figures/, and drafted their captions.

## Trimming
- Me: asked the AI to trim the whole writeup, including my sections.
- AI: trimmed every section to fit 2 pages (A4, 11 pt, checked by rendering
  a PDF). In my results and "How sure" sections it cut and merged sentences
  and lightly reworded some of them. The untrimmed version is saved as
  writeup/WRITEUP-DRAFT-before-trim.md.

## October 2026 graded (19 December 2026)
- Me: asked the AI to check BPS for October 2026.
- AI: read October 2026 from the BPS table (last updated 1 December 2026),
  compared it with October 2025, and scored the forecast locked on
  24 November 2026 (project-notes/october_2026_graded.csv).
- Result: 8 of 10 series grew. Improved model -1.37, model 1 -2.30,
  coin flip -3.01. The improved model was on the correct side of 50% for
  all 10 series.

## October updates to writeup and video
- Me: approved three changes.
- AI: replaced the October PENDING note in my results section, updated one
  line in my "How sure" section, shortened the new sentence to keep 2 pages,
  and saved the video script with a new last sentence
  (video/VIDEO-SCRIPT-DRAFT.md).

## Video editing
- Me: recorded the video myself, reading the script.
- AI: cut dead air and shortened pauses (76.6 s to 58.6 s), transcribed it
  for timing, burned in captions, and added a model card and both figures as
  cutaways, plus a map of the 5 ports in part 1 (video/PAI_video_final.mp4).
- AI: added opening and closing title cards to the video (59.6 s total).
- AI: cut me out of the background (person segmentation) and placed me in front of every graphic, like a weather presenter, shrinking me to the right corner while a graphic is on screen. Graphics were scaled to 78% to make room. The version with graphics covering the full frame is saved as video/PAI_video_final_fullframe.mp4.
- AI: made the thumbnail (1920x1080) from a frame of my video: cut me out of the background, added the title and subtitle. File: thumbnail/PAI thumbnail.png. Title wording is the video's own title.
- AI: prepared a clean folder for GitHub (github-upload/): README, code, data CSVs, results, writeup, video and thumbnail. Left out the course starter bundle files until I check whether I may republish them. All 5 scripts ran from a clean copy.

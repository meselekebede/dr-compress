@echo off
REM Runs the laptop latency pilot for the four candidate models (Windows cmd). UNTESTED as a batch file.
REM Before running: plug in, set Power mode to "Best performance", close browsers/other heavy programs,
REM and put pilot_queries.txt and pilot_passages.txt (from the Colab zip) in this folder.
for %%m in (bert-base-uncased roberta-base distilbert-base-uncased nreimers/MiniLM-L6-H384-uncased) do (
  python latency_bench.py --model %%m --queries pilot_queries.txt --passages pilot_passages.txt --n-queries 200 --threads 1 4 --tag laptop_pilot2
)

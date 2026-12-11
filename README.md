# Agentic Business Data & Consumer Review RAG System

Ask business questions in plain English and get answers from **two kinds of data**:

- **Sales database (structured):** "Which channel has the highest average order value?" → the app writes SQL, runs it, shows a chart and a short answer.
- **Customer reviews (unstructured):** "What are customers complaining about in sunscreen reviews from the South?" → the app finds the most relevant reviews (RAG + FAISS) and answers with citations like [R0123].
- **Both:** "Onion hair oil sales dropped in July in Delhi. Why?" → combines numbers and customer opinions.

The app (called **Brand Pulse**) has four pages:

- **Ask:** chat with the AI agent. Every answer shows an evidence trail: which data source it used, whether the SQL ran or fixed itself, whether every figure matches the data, and whether its review citations are real.
- **Overview:** an exact sales dashboard (no AI) with period, channel and region filters, KPIs compared with the previous period, trends, top products and stock alerts.
- **Reviews:** rating distribution, AI-extracted complaint and praise themes with suggested next steps, and the latest critical reviews.
- **Data:** browse and download every table.

Built with Python, LangChain, Google Gemini, FAISS, SQLite, Streamlit and Plotly. Data is a synthetic beauty & personal care store (15 products, ~10,000 orders, 900 reviews).

## Setup (Windows, about 10 minutes)

1. Install Python 3.10 or newer from python.org. Tick "Add Python to PATH" during install.
2. Open a terminal in this folder (in File Explorer, click the address bar, type `cmd`, press Enter).
3. Create a virtual environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Get a free Gemini API key at https://aistudio.google.com/apikey.
5. Copy `.env.example` to a new file named `.env`, then paste your key after `GOOGLE_API_KEY=`.
6. Create the data and the review index:
   ```
   python data/generate_data.py
   python build_index.py
   ```
7. Start the app:
   ```
   streamlit run app.py
   ```
   It opens in your browser at http://localhost:8501.

8. Measure accuracy (optional):
   ```
   python -m eval.run_eval
   ```

On Mac or Linux, use `source .venv/bin/activate` instead of `.venv\Scripts\activate`.

## Demo questions

- Which 5 products made the most revenue?
- Show monthly sunscreen revenue
- Which channel has the highest average order value?
- Which products are low on stock and in which warehouse?
- What are customers complaining about in sunscreen reviews from the South?
- Why are people unhappy with the niacinamide serum?
- Onion hair oil sales dropped in July in Delhi. Why?
- How do quick commerce customers feel about delivery?

## Project structure

```
app.py                  Streamlit app, 4 pages: Ask, Overview, Reviews, Data
.streamlit/config.toml  Theme (colors) for the app
build_index.py          Embeds all reviews into a FAISS vector index
data/generate_data.py   Creates shop.db (sales) and reviews.csv
src/agent.py            Router: decides SQL vs reviews vs both, then combines answers
src/sql_tool.py         Text-to-SQL with safety checks and self-correction
src/review_rag.py       RAG over reviews with citations + theme extraction
src/evaluator.py        Hallucination checks (citation check, number grounding)
src/charts.py           Chart styling + picks a line or bar chart for AI answers
src/metrics.py          Exact KPI and dashboard numbers (pandas, no AI)
src/llm.py, config.py   Model and settings
eval/                   Test questions and the accuracy script
```

## Troubleshooting

- **"GOOGLE_API_KEY is missing"**: the `.env` file isn't set up. See step 5.
- **Model not found (404)**: the app picks the newest Gemini flash model automatically. To force one, add `GEMINI_MODEL=<model name>` to `.env`.
- **429 / quota error**: the free tier limits requests per minute. Wait a minute and try again.
- **"No such file ... index"**: run `python build_index.py` first.

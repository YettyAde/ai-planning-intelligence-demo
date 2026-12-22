# AI Planning Intelligence (case study demo)

A weekly planning tool for a consumer products supplier that sells through four retailers and its own website. It flags which products will run short or pile up over the next 26 weeks, what to do about each, by when, and who owns the decision. Planners review the recommendations and act in their ERP.

> Built on synthetic data for an interview case study. Not affiliated with Keter or any retailer. All products, stores and numbers are made up (generate_data.py, seed 42).

## How it works

1. **Forecast.** Holt-Winters (damped trend, 52-week seasonality) per product and channel, with Croston for intermittent items. Promotion weeks are cleaned from history and measured lift is added back; Sales' planned lift is never used in the forecast.
2. **Planning rules.** Weekly stock projection: stock + deliveries - forecast sales, against lead times and safety stock. Flags stockouts, order-by dates, excess, hidden store stockouts, promotions on short stock, initial allocation trade-offs (fair share vs margin first), fill rate and sell-through.
3. **AI briefing.** Claude writes a plain-English weekly briefing. A Python checker looks up every number it cites in the planning tables and flags any that do not match.

## Results (synthetic data)

- Backtest, last 26 weeks, 4 weeks ahead: **WAPE 16.5%** vs 21.0% for a last-year repeat; **15.3%** vs 32.6% in promotion weeks.
- 260+ automated tests (pytest) on data, forecast, supply, stores, service and the briefing checker.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The computed results are in outputs/, so the app runs straight away. To rebuild them: python generate_data.py, then run pipeline/forecast.py, backtest.py, allocation.py, radar.py, stores.py, service.py and briefing.py in that order. Without Claude Code or an ANTHROPIC_API_KEY the AI briefing page shows the last saved briefing; the checker still runs.

## Layout

- app.py: Streamlit app (Overview, Demand and accuracy, Supply, AI briefing)
- pipeline/: forecast, backtest, allocation, projection (radar), stores, service, briefing and checker
- data/: synthetic input data; _truth.json is used only by tests
- tests/: pytest suite

Built with Claude Code, Python, pandas, statsmodels, Streamlit and Plotly.

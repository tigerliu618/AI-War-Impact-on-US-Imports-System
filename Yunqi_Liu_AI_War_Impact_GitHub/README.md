# AI War Impact on the U.S. Import System

**Author: Yunqi Liu (Senior Student)**  
**Mentor: Dr. Qingyang Xiao**

Educational Streamlit prototype derived from the included original Colab notebook. Simulates economic disruptions using synthetic data, random forest, a multilayer neural network (scikit-learn fallback by default; optional PyTorch), Q-learning, an illustrative Folium map, and a rule-based AI analyst. No API keys required for simulation. Optional official-data connector functions are retained in engine.py but are not wired into the dashboard or training pipeline.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository, e.g. `AI-War-Impact-US-Imports`.
2. Extract this ZIP and upload all contents, including hidden `.streamlit` and `.gitignore` files, to the repository root.
3. Visit https://share.streamlit.io/ and select Create app, choose your repository and main branch, and set the main file to `app.py`.
4. Select Python 3.12 in advanced settings and deploy. First startup trains models; subsequent sessions reuse cached models.

## Local Windows setup
Run `start_windows.bat` or use Python 3.12: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.

## Visitor counter
Counts one visit per Streamlit session, not unique humans; refreshes/reconnections may create new sessions. Widget interactions do not increment it. Starts at zero before first visit. SQLite is automatic but cloud filesystem resets can erase totals. For a durable shared counter, provision a PostgreSQL database (e.g. Neon or Supabase), then set `VISITOR_DATABASE_URL = "postgresql://..."` in Streamlit Cloud app secrets. The database user needs permission to create and update the counter table. Do not commit credentials. Database errors display Unavailable rather than inventing counts. Existing SQLite totals are not automatically migrated to PostgreSQL.

## Limitations
Synthetic training and evaluation do not establish real-world forecasting accuracy. Map location overrides affect visualization only; scenario coefficients drive forecasts. Local checkout tax and import tariff changes are separate assumptions. Maps require internet access for tiles. The default lightweight dependency set uses the notebook's scikit-learn neural-network fallback; install PyTorch separately to enable its original DNN architecture. The original notebook contains optional live-data examples. The analyst is rule-based, not an LLM. No live deployment is performed by this package.

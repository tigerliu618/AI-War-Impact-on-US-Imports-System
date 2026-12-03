import io
import json
import zipfile
from dataclasses import replace, asdict
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from counter import record_visit

st.set_page_config(page_title='AI War Impact | US Imports', page_icon='🌐', layout='wide')
st.title('AI War Impact on the U.S. Import System')
st.caption('Author: Yunqi Liu  |  Mentor: Dr. Qingyang Xiao')
if 'visit_count' not in st.session_state:
    st.session_state.visit_count, st.session_state.counter_mode = record_visit()
st.sidebar.metric('Total app visits', st.session_state.visit_count if st.session_state.visit_count is not None else 'Unavailable')
st.sidebar.caption(st.session_state.counter_mode + ' • Counts sessions, not unique people.')
st.warning('Educational simulation using synthetic training data. Not a live conflict tracker or validated economic forecast.')
@st.cache_resource(show_spinner='Training forecasting models (first startup only)...')
def load_engine():
    import engine
    return engine
e = load_engine()
with st.sidebar.form('scenario'):
    st.header('Scenario controls')
    product=st.selectbox('Import product', list(e.PRODUCTS))
    scenario=st.selectbox('Disruption region', list(e.SCENARIOS))
    severity=st.slider('Severity',0,100,76)
    duration=st.slider('Duration (months)',1,36,10)
    horizon=st.slider('Forecast horizon (months)',3,36,12)
    market=st.selectbox('US market',['National','Northeast','South','Midwest','West'])
    tax=st.number_input('Local checkout tax (%)',0.,20.,0.,0.25)
    tariff=st.number_input('Tariff change (percentage points)',-5.,50.,1.5,0.25)
    budget=st.selectbox('Policy budget',['Moderate','Low','High'])
    custom=st.checkbox('Override map location')
    lat=st.number_input('Latitude',-90.,90.,26.5)
    lon=st.number_input('Longitude',-180.,180.,56.3)
    radius=st.number_input('Radius (km)',1.,5000.,500.)
    submitted=st.form_submit_button('Run AI simulation',type='primary')
@st.cache_data(show_spinner='Simulating economic impacts and mitigation policies...')
def simulate(params):
    cfg=replace(e.CONFIG,**params)
    forecast,_=e.predict_scenario(cfg)
    q=e.train_q_policy(e.PRODUCTS[cfg.product],e.SCENARIOS[cfg.scenario],budget_level=cfg.policy_budget_level,episodes=3500,seed=cfg.random_seed)
    policy=e.recommend_policy_actions(cfg,forecast,q)
    forecast=forecast.merge(policy[['date','recommended_action','synthetic_policy_cost']],on='date',how='left')
    return forecast,policy,e.create_impact_map(cfg,forecast).get_root().render(),e.generate_agent_report(cfg,forecast,e.metrics_df,e.importance_df)
if submitted or 'params' not in st.session_state:
    st.session_state.params=dict(product=product,scenario=scenario,severity=float(severity),duration_months=duration,forecast_horizon_months=horizon,us_market=market,local_sales_tax_pct=tax,emergency_tariff_delta_pct=tariff,policy_budget_level=budget,custom_conflict_latitude=lat if custom else None,custom_conflict_longitude=lon if custom else None,custom_conflict_radius_km=radius if custom else None)
params=st.session_state.params
f,policy,map_html,report=simulate(params)
st.subheader(params['product']+' | '+params['scenario'])
a,b,c,d=st.columns(4)
a.metric('Peak price change',f"{f.price_change_pct.max():.1f}%")
b.metric('Peak shortage risk',f"{f.shortage_risk_pct.max():.1f}%")
c.metric('Lowest import index',f"{f.import_volume_index.min():.1f}")
d.metric('Peak checkout price',f"${f.projected_checkout_price_usd.max():,.2f}")
tabs=st.tabs(['Forecast dashboard','Impact map','AI analyst','Mitigation policy','Model diagnostics','Data & exports'])
with tabs[0]:
    st.caption('Dates follow the synthetic dataset timeline, not live market observations.')
    for title,cols in [('Price and checkout cost (USD)',['baseline_price_usd','projected_pre_tax_price_usd','projected_checkout_price_usd']),('Shortage risk (%)',['shortage_risk_pct']),('Supply and demand indices',['supply_index','demand_index','import_volume_index']),('Inventory and port delays (days)',['inventory_days','port_delay_days'])]:
        st.subheader(title); st.line_chart(f.set_index('date')[cols])
    st.dataframe(f,use_container_width=True)
with tabs[1]:
    st.caption('Illustrative economic links, not actual shipping routes. Location override changes the map, not the selected scenario shock coefficients.')
    components.html(map_html,height=620,scrolling=True)
with tabs[2]:
    st.caption('Rule-based explainable AI analyst; no external LLM required.')
    st.markdown(report)
with tabs[3]:
    st.caption('Q-learning recommendations optimize a synthetic cost function, not real policy outcomes.')
    st.dataframe(policy,use_container_width=True)
    st.bar_chart(policy.recommended_action.value_counts())
with tabs[4]:
    st.write('Neural network:',e.deep_model_name)
    st.dataframe(e.metrics_df,use_container_width=True)
    st.bar_chart(e.importance_df.head(15).set_index('feature')['importance'])
    st.line_chart(pd.DataFrame({'Training history':e.deep_loss_history}))
with tabs[5]:
    st.dataframe(e.product_catalog_df,use_container_width=True)
    st.dataframe(e.scenario_catalog_df,use_container_width=True)
    st.download_button('Download forecast CSV',f.to_csv(index=False),'forecast.csv','text/csv')
    st.download_button('Download analyst report',report,'report.md','text/markdown')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in {'forecast.csv':f.to_csv(index=False),'policy.csv':policy.to_csv(index=False),'metrics.csv':e.metrics_df.to_csv(index=False),'feature_importance.csv':e.importance_df.to_csv(index=False),'report.md':report,'map.html':map_html,'scenario.json':json.dumps(asdict(replace(e.CONFIG,**params)),indent=2)}.items(): z.writestr(name,data)
    st.download_button('Download complete simulation ZIP',buf.getvalue(),'simulation.zip','application/zip')
st.divider()
st.caption('Developed by Yunqi Liu • Mentored by Dr. Qingyang Xiao • Educational research prototype')

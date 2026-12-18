"""Working prototype: churn scoring and retention targeting with the study's recommended model.

Run from the churn_project folder:
    app\\.venv\\Scripts\\streamlit run app\\app.py
"""
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model_core as mc

st.set_page_config(page_title='Churn retention prototype', page_icon='📉', layout='wide', initial_sidebar_state='expanded')


@st.cache_resource(show_spinner='Loading the trained models…')
def get_bundle():
    return mc.load_bundle()


@st.cache_data(show_spinner=False)
def load_holdout():
    return pd.read_csv(mc.HOLDOUT_PATH)


@st.cache_data(show_spinner='Scoring customers with all seven learners…')
def score_csv(data: bytes):
    b = get_bundle()
    raw = pd.read_csv(io.BytesIO(data))
    ids, H = mc.prepare(raw, b)
    p, votes, _ = mc.score(H, b)
    return pd.DataFrame({'CustomerID': ids, 'churn_probability': p, 'baseline_votes': votes})


if not mc.MODEL_PATH.exists():
    st.error('No trained model found. Run `py -3.12 app/train_final_model.py` from the churn_project folder first.')
    st.stop()
b = get_bundle()

# ---------------- sidebar: retention offer assumptions ----------------
with st.sidebar:
    st.header('Retention offer')
    st.caption('Illustrative values (Section 2.7). Change them to match your own offer.')
    gamma = st.slider('Acceptance rate γ (share of would-be leavers who stay)', 0.05, 0.90, b['cost_defaults']['gamma'], 0.05)
    value = st.number_input('Value V of a retained customer', min_value=1.0, value=b['cost_defaults']['value'], step=10.0)
    cost = st.number_input('Cost c of one offer', min_value=0.0, value=b['cost_defaults']['cost'], step=1.0)
    t_star = mc.threshold(gamma, value, cost)
    st.metric('Contact threshold t* = c / (γV)', f'{t_star:.2f}')
    if t_star >= 1:
        st.warning('With these values no offer can pay for itself, so nobody is contacted.')
    st.divider()
    st.caption(f"Model: S1 | None, a logistic-regression stack of seven learners, trained on "
               f"{b['n_rows']:,} labeled customers on {b['trained_at']}. "
               f"Baseline: B1 | SMOTE, the hard vote of five learners with SMOTE [9].")

st.title('Customer churn retention prototype')
st.write('Scores Cell2Cell telecom customers with the study\'s recommended model, decides whom to contact with '
         'a retention offer, and shows what drives each score.')

tab_one, tab_list, tab_about = st.tabs(['Score one customer', 'Score a customer list', 'About the model'])

# ---------------- tab 1: one customer ----------------
with tab_one:
    hold = load_holdout()
    src = st.radio('Start from', ['A customer from the holdout file', 'A typical customer'], horizontal=True)
    if src.startswith('A customer'):
        id_list = hold['CustomerID'].tolist()
        asked = st.query_params.get('customer', '')   # e.g. http://localhost:8501/?customer=3022154
        start_idx = id_list.index(int(asked)) if asked.isdigit() and int(asked) in set(id_list) else 0
        cid = st.selectbox('Customer ID (20,000 unlabeled holdout customers)', id_list, index=start_idx)
        template = hold[hold['CustomerID'] == cid].iloc[0].to_dict()
    else:
        cid = 'typical'
        template = {c: b['defaults'][c] for c in b['feature_columns']}
        template['CustomerID'] = 'typical'

    def start(c):
        v = template.get(c)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = np.nan
        return b['defaults'][c] if np.isnan(v) else v

    with st.form('customer'):
        st.write('Edit the fields below; every other field keeps the starting customer\'s value.')
        cols = st.columns(3)
        edits = {}
        for i, c in enumerate(mc.FORM_NUMERIC):
            edits[c] = cols[i % 3].number_input(mc.LABELS[c], value=float(start(c)), key=f'{cid}-{c}')
        for c in mc.FORM_CATEGORICAL:
            opts = b['cat_options'][c]
            cur = str(template.get(c, b['defaults'][c]))
            edits[c] = cols[len(mc.FORM_NUMERIC) % 3].selectbox(mc.LABELS[c], opts,
                                                               index=opts.index(cur) if cur in opts else 0,
                                                               key=f'{cid}-{c}')
        submitted = st.form_submit_button('Score this customer', type='primary')

    row = pd.DataFrame([{**template, **edits}])
    _, H1 = mc.prepare(row, b)
    p_arr, votes_arr, Z = mc.score(H1, b)
    p, votes = float(p_arr[0]), int(votes_arr[0])
    gain = gamma * value * p - cost
    contact = p > t_star

    c1, c2, c3 = st.columns(3)
    c1.metric('Churn probability', f'{p:.1%}',
              help='Probability from the S1 | None stack. Its cross-validated calibration error (ECE) is 0.014.')
    c2.metric('Riskier than (share of customers)', f'{mc.percentile(p, b):.0%}',
              help='Compared with out-of-fold scores of the 51,047 training customers.')
    c3.metric('Expected value of an offer', f'{gain:,.1f}', help='γ × V × p − c')
    if contact:
        st.success(f'**Contact this customer.** The churn probability {p:.2f} is above t* = {t_star:.2f}, '
                   f'so an offer is expected to gain {gain:,.1f} currency units.')
    else:
        st.info(f'**Do not contact.** The churn probability {p:.2f} is not above t* = {t_star:.2f}, '
                f'so an offer is expected to lose {abs(gain):,.1f} currency units.')
    st.caption(f'Baseline (B1 | SMOTE): {votes} of 5 learners vote "churn", so the hard vote would '
               f'{"flag" if votes >= 3 else "not flag"} this customer. The baseline gives no probability, '
               'so it cannot weigh the offer\'s cost.')

    left, right = st.columns([3, 2])
    with left:
        st.subheader('What drives this score')
        sv = mc.explain(H1, b).rename('shap').reset_index().rename(columns={'index': 'feature'})
        sv['direction'] = np.where(sv['shap'] > 0, 'Raises churn risk', 'Lowers churn risk')
        chart = alt.Chart(sv).mark_bar().encode(
            x=alt.X('shap:Q', title='SHAP value (CatBoost, log-odds)'),
            y=alt.Y('feature:N', sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color('direction:N', scale=alt.Scale(domain=['Raises churn risk', 'Lowers churn risk'],
                                                           range=['#d1495b', '#2e86ab']), legend=alt.Legend(title=None, orient='bottom')),
            tooltip=['feature', alt.Tooltip('shap:Q', format='.3f')])
        st.altair_chart(chart, width='stretch')
        st.caption('TreeSHAP on the CatBoost learner, which carries the largest weight in the stack. '
                   'It shows what the model uses, not what causes churn.')
    with right:
        st.subheader('Each learner\'s probability')
        lw = pd.DataFrame({'Learner': b['learner_names'], 'Probability': Z.iloc[0].round(3).values,
                           'Stack weight': [b['meta_coef'][n] for n in b['learner_names']]})
        st.dataframe(lw, hide_index=True, width='stretch')
        st.caption('The stack combines these with the learned weights; weak learners get almost none.')

# ---------------- tab 2: customer list ----------------
with tab_list:
    st.write('Score a whole list in Cell2Cell format and get the contact list for the current offer assumptions.')
    choice = st.radio('Customers to score', ['The 20,000 holdout customers', 'Upload a CSV file'], horizontal=True)
    data = None
    if choice.startswith('The 20,000'):
        if st.button('Score the holdout file', type='primary') or st.session_state.get('holdout_scored'):
            st.session_state['holdout_scored'] = True
            data = mc.HOLDOUT_PATH.read_bytes()
    else:
        up = st.file_uploader('CSV with the same columns as cell2celltrain.csv (Churn may be blank)', type='csv')
        if up is not None:
            data = up.getvalue()

    if data is not None:
        try:
            res = score_csv(data).copy()
        except ValueError as e:
            st.error(str(e))
            st.stop()
        p = res['churn_probability'].to_numpy()
        res['risk_level'] = mc.risk_level(p)
        res['contact'] = p > t_star
        res['expected_gain'] = gamma * value * p - cost
        res['baseline_flag'] = res['baseline_votes'] >= 3
        con = res['contact'].to_numpy()

        m = st.columns(4)
        m[0].metric('Customers scored', f'{len(res):,}')
        m[1].metric('To contact', f'{con.sum():,}', help=f'{con.mean():.1%} of customers have a churn probability above t* = {t_star:.2f}')
        m[2].metric('Expected churners', f'{p[con].sum():,.0f}', help='Sum of the churn probabilities of the customers to contact')
        m[3].metric('Expected profit', f'{res.loc[con, "expected_gain"].sum():,.0f}', help='Sum of γ × V × p − c over the customers to contact')
        bl = res['baseline_flag'].to_numpy()
        st.caption(f'{con.mean():.1%} of the customers are above t* = {t_star:.2f}. For comparison, the baseline hard vote flags {bl.sum():,} customers; valued with the same '
                   f'probabilities, contacting them would give an expected profit of '
                   f'{res.loc[bl, "expected_gain"].sum():,.0f}. {int((bl & con).sum()):,} customers are on both lists. '
                   'These are model-based expectations, not measured results.')

        hist = alt.Chart(res).mark_bar(color='#2a78d6').encode(
            x=alt.X('churn_probability:Q', bin=alt.Bin(step=0.025), title='Churn probability'),
            y=alt.Y('count():Q', title='Customers'))
        rule = alt.Chart(pd.DataFrame({'t': [min(t_star, 1.0)]})).mark_rule(color='#333', strokeDash=[4, 3]).encode(x='t:Q')
        st.altair_chart(hist + rule, width='stretch')
        st.caption('Dashed line: contact threshold t*. Customers to its right are on the contact list.')

        tiers = res['risk_level'].value_counts().reindex(res['risk_level'].cat.categories).rename('Customers')
        st.dataframe(tiers.to_frame().assign(Share=lambda d: (d['Customers'] / len(res)).map('{:.1%}'.format)), width='content')

        st.subheader('Highest-risk customers')
        view = res.sort_values('churn_probability', ascending=False)
        st.dataframe(view.head(200), hide_index=True, width='stretch',
                     column_config={'churn_probability': st.column_config.ProgressColumn('Churn probability', min_value=0.0, max_value=1.0, format='%.3f'),
                                    'expected_gain': st.column_config.NumberColumn('Expected gain', format='%.1f')})
        st.download_button('Download all scores (CSV)', view.to_csv(index=False).encode(), 'churn_scores.csv', 'text/csv')

# ---------------- tab 3: about ----------------
with tab_about:
    st.subheader('How the prototype works')
    st.markdown(
        '1. **Clean** each record with the study\'s fixed rules ("Unknown" and zero ages become missing).\n'
        '2. **Score** it with seven learners (Decision Tree, Random Forest, KNN, SVC, XGBoost, LightGBM, CatBoost), '
        'each with the leakage-safe preprocessing of Section 2.2.\n'
        '3. **Combine** their probabilities with the logistic-regression meta-learner (stacking). No SMOTE is used, '
        'and no separate calibrator, because the stack is already calibrated.\n'
        '4. **Decide**: contact the customer when the probability exceeds t* = c / (γV).\n'
        '5. **Explain** the score with TreeSHAP on the CatBoost learner.')
    st.subheader('Validated performance (15-fold cross-validation, final run)')
    st.dataframe(pd.DataFrame({
        'Measure': ['PR-AUC', 'ECE (lower is better)', 'Top-decile lift', 'Expected profit per fold'],
        'Baseline B1 | SMOTE': ['0.363', '0.122', '1.58', '3,712'],
        'This model S1 | None': ['0.473', '0.014', '1.97', '11,139'],
    }), hide_index=True, width='content')
    st.caption('From the Results and Discussion (Tables 9 and 10). The app\'s model is the same pipeline refitted on all '
               'labeled customers; the figures come from cross-validating that pipeline, not from testing this particular fit.')
    st.subheader('Limits of this prototype')
    st.markdown(
        '- Trained on one U.S. dataset without time order; scores for other markets need local data first.\n'
        '- Costs γ, V and c are assumptions, so expected profits are illustrative.\n'
        '- SHAP explains the CatBoost learner, not the whole stack, and shows association, not cause.\n'
        '- Holdout customers have no churn labels, so the list results are expectations, not measured outcomes.')
    with st.expander('Model details'):
        st.write({'Stack weights': b['meta_coef'], 'Intercept': round(b['meta_intercept'], 3),
                  'Training rows': b['n_rows'], 'Churn rate': round(b['churn_rate'], 4),
                  'Trained': b['trained_at'], 'Libraries': b['versions']})

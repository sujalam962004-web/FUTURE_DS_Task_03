import pandas as pd
import numpy as np

# ── 1. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv(r"C:\Users\SUJAL A M\Downloads\global_web_traffic_2026.csv")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nNull counts:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)

# ── 2. Inspect & Validate ─────────────────────────────────────────────────────
print("\nSample rows:")
print(df.head())

print("\nBasic stats:")
print(df.describe())

print("\nUnique categories:", df['category'].unique())
print("Unique markets:", df['primary_market'].unique())

# ── 3. Clean ──────────────────────────────────────────────────────────────────
# No nulls were found, but defensive handling anyway
df.dropna(inplace=True)

# Ensure correct dtypes
df['global_rank']             = df['global_rank'].astype(int)
df['monthly_visits']          = df['monthly_visits'].astype(int)
df['bounce_rate_pct']         = df['bounce_rate_pct'].astype(float)
df['avg_session_duration_s']  = df['avg_session_duration_s'].astype(float)
df['stickiness_index']        = df['stickiness_index'].astype(float)
df['last_crawled']            = pd.to_datetime(df['last_crawled'])

# Strip whitespace from string columns
df['domain']         = df['domain'].str.strip()
df['category']       = df['category'].str.strip()
df['primary_market'] = df['primary_market'].str.strip()

# Remove duplicate domains if any
df.drop_duplicates(subset=['domain'], keep='first', inplace=True)

# Sanity check: bounce rate must be 0–100
df = df[(df['bounce_rate_pct'] >= 0) & (df['bounce_rate_pct'] <= 100)]

# Sanity check: visits and session duration must be positive
df = df[(df['monthly_visits'] > 0) & (df['avg_session_duration_s'] > 0)]

print("\nCleaned shape:", df.shape)

# ── 4. Derive Funnel Stages ───────────────────────────────────────────────────
# The dataset has no explicit lead/customer columns.
# Funnel stages are derived from available engagement signals:
#
#   Visitors  — raw monthly_visits (given)
#   Engaged   — visitors who did NOT bounce → visitors × (1 - bounce_rate/100)
#   Leads     — engaged users who returned/showed intent → engaged × (stickiness/100)
#   Customers — leads who converted based on session depth → leads × (session/max_session × 0.30)
#
# The 0.30 cap represents a realistic max close rate and keeps numbers grounded.

max_session = df['avg_session_duration_s'].max()

# ── 5. Category-level Funnel Aggregation ─────────────────────────────────────
cat = df.groupby('category').agg(
    domains        = ('domain',                 'count'),
    visitors       = ('monthly_visits',         'sum'),
    avg_bounce     = ('bounce_rate_pct',        'mean'),
    avg_session    = ('avg_session_duration_s', 'mean'),
    avg_stickiness = ('stickiness_index',       'mean')
).reset_index()

# Funnel stage derivation
cat['engaged']   = (cat['visitors'] * (100 - cat['avg_bounce']) / 100).astype(int)
cat['leads']     = (cat['engaged']  * cat['avg_stickiness'] / 100).astype(int)
cat['customers'] = (cat['leads']    * (cat['avg_session'] / max_session) * 0.30).astype(int)

# Conversion rates
cat['traffic_to_lead_pct']   = (cat['leads']     / cat['visitors']  * 100).round(2)
cat['lead_to_customer_pct']  = (cat['customers'] / cat['leads']     * 100).round(2)
cat['overall_conv_pct']      = (cat['customers'] / cat['visitors']  * 100).round(4)

# Drop-off at each stage
cat['drop_visitors_to_engaged']  = cat['visitors'] - cat['engaged']
cat['drop_engaged_to_leads']     = cat['engaged']  - cat['leads']
cat['drop_leads_to_customers']   = cat['leads']    - cat['customers']

cat['drop_pct_stage1'] = (cat['drop_visitors_to_engaged'] / cat['visitors'] * 100).round(1)
cat['drop_pct_stage2'] = (cat['drop_engaged_to_leads']    / cat['engaged']  * 100).round(1)
cat['drop_pct_stage3'] = (cat['drop_leads_to_customers']  / cat['leads']    * 100).round(1)

print("\nCategory Funnel:")
print(cat[['category','visitors','engaged','leads','customers',
           'traffic_to_lead_pct','lead_to_customer_pct','overall_conv_pct']].to_string())

# ── 6. Market-level Funnel Aggregation ───────────────────────────────────────
mkt = df.groupby('primary_market').agg(
    domains        = ('domain',                 'count'),
    visitors       = ('monthly_visits',         'sum'),
    avg_bounce     = ('bounce_rate_pct',        'mean'),
    avg_session    = ('avg_session_duration_s', 'mean'),
    avg_stickiness = ('stickiness_index',       'mean')
).reset_index()

mkt['engaged']   = (mkt['visitors'] * (100 - mkt['avg_bounce']) / 100).astype(int)
mkt['leads']     = (mkt['engaged']  * mkt['avg_stickiness'] / 100).astype(int)
mkt['customers'] = (mkt['leads']    * (mkt['avg_session'] / max_session) * 0.30).astype(int)

mkt['traffic_to_lead_pct']  = (mkt['leads']     / mkt['visitors'] * 100).round(2)
mkt['lead_to_customer_pct'] = (mkt['customers'] / mkt['leads']    * 100).round(2)

print("\nMarket Funnel:")
print(mkt[['primary_market','visitors','leads','customers',
           'traffic_to_lead_pct','lead_to_customer_pct']].to_string())

# ── 7. Overall KPIs ───────────────────────────────────────────────────────────
total_visitors  = cat['visitors'].sum()
total_leads     = cat['leads'].sum()
total_customers = cat['customers'].sum()

t2l_overall = total_leads     / total_visitors * 100
l2c_overall = total_customers / total_leads    * 100
ovr_conv    = total_customers / total_visitors * 100

print(f"\n── Overall KPIs ──")
print(f"Total Visitors  : {total_visitors/1e9:.1f}B")
print(f"Total Leads     : {total_leads/1e9:.1f}B")
print(f"Total Customers : {total_customers/1e6:.0f}M")
print(f"Traffic → Lead  : {t2l_overall:.1f}%")
print(f"Lead → Customer : {l2c_overall:.1f}%")
print(f"Overall Conv    : {ovr_conv:.4f}%")

# ── 8. Export Cleaned + Derived Data ─────────────────────────────────────────
df.to_csv('cleaned_traffic.csv', index=False)
cat.to_csv('funnel_by_category.csv', index=False)
mkt.to_csv('funnel_by_market.csv', index=False)

print("\nExported: cleaned_traffic.csv, funnel_by_category.csv, funnel_by_market.csv")
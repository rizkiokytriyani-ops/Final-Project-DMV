
import html
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

st.set_page_config(
    page_title="Supermarket Customer Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
.stApp{background:#f7f8f5;color:#18231d;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"]{background:#13251d}
[data-testid="stSidebar"] *{color:#eef5f0!important}

/* Keep sidebar input values clearly visible */
[data-testid="stSidebar"] input[type="number"]{
    background:#ffffff!important;
    color:#18231d!important;
    -webkit-text-fill-color:#18231d!important;
    caret-color:#18231d!important;
}
[data-testid="stSidebar"] input[type="number"]::placeholder{
    color:#7b857f!important;
    -webkit-text-fill-color:#7b857f!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div{
    background:#ffffff!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{
    color:#18231d!important;
}
.hero{background:linear-gradient(135deg,#17392c,#1f6b4f,#3f8f68);border-radius:24px;padding:32px;margin-bottom:24px;color:white;box-shadow:0 16px 35px rgba(31,107,79,.16)}
.hero-badge{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:6px 12px;font-size:.72rem;font-weight:700;letter-spacing:1px}
.hero h1{font-family:'Playfair Display',serif;font-size:2.5rem;line-height:1.05;margin:12px 0 10px;color:white}
.hero p{color:#e6f1eb;max-width:850px;line-height:1.6;margin:0}
.brand-title{font-size:1.3rem;font-weight:700}.brand-sub{color:#a9beb2!important;font-size:.78rem}
.section-kicker{color:#1f6b4f;font-size:.72rem;font-weight:700;letter-spacing:1.2px;text-transform:uppercase}
.section-title{font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:700;margin-bottom:4px}
.section-subtitle{color:#6c776f;margin-bottom:18px}
.metric-card{background:white;border:1px solid #e5e9e3;border-radius:18px;padding:17px;min-height:115px;box-shadow:0 7px 20px rgba(25,45,35,.045)}
.metric-label{color:#6c776f;font-size:.76rem;font-weight:600;text-transform:uppercase;letter-spacing:.6px}
.metric-value{font-size:1.8rem;font-weight:700;margin-top:6px;letter-spacing:-.5px}
.metric-note{color:#8a948e;font-size:.72rem;margin-top:5px}
.insight-card{background:white;border:1px solid #e5e9e3;border-left:5px solid #3f8f68;border-radius:16px;padding:17px 20px;margin:8px 0 14px;box-shadow:0 7px 20px rgba(25,45,35,.035)}
.insight-card h4{margin:0 0 6px}.insight-card p{margin:0;color:#56635b;line-height:1.6}
.footer{text-align:center;color:#8a948e;font-size:.75rem;padding:28px 0 10px}
</style>
""", unsafe_allow_html=True)

REQ = ["Member_number", "Date", "itemDescription"]
FEATURES = ["Frequency", "Total_Items", "Product_Diversity", "Recency"]

def esc(x): return html.escape(str(x))
def fmt(x, d=0): return "-" if pd.isna(x) else f"{x:,.{d}f}"
def metric(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{esc(label)}</div><div class="metric-value">{esc(value)}</div><div class="metric-note">{esc(note)}</div></div>', unsafe_allow_html=True)
def insight(title, text):
    st.markdown(f'<div class="insight-card"><h4>{esc(title)}</h4><p>{esc(text)}</p></div>', unsafe_allow_html=True)
def style_fig(fig, h=390):
    fig.update_layout(template="plotly_white",height=h,margin=dict(l=20,r=20,t=55,b=20),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans",color="#18231d"))
    fig.update_xaxes(showgrid=True,gridcolor="#edf0ec")
    fig.update_yaxes(showgrid=True,gridcolor="#edf0ec")
    return fig
def rule_text(x):
    if isinstance(x,(set,frozenset,list,tuple)): return ", ".join(sorted(map(str,x)))
    return str(x)

def find_dataset():
    folder=Path(__file__).resolve().parent/"dataset"
    preferred=folder/"supermarket.csv"
    if preferred.exists(): return preferred
    files=sorted(folder.glob("*.csv"))
    return files[0] if files else None

def baskets(df):
    return df.groupby(["Member_number","Date"])["itemDescription"].apply(list).reset_index(name="Items")

def onehot(b):
    if b.empty: return pd.DataFrame()
    te=TransactionEncoder()
    arr=te.fit(b["Items"].tolist()).transform(b["Items"].tolist())
    return pd.DataFrame(arr,columns=te.columns_)

@st.cache_data(show_spinner=False)
def analyze(raw, k, support, confidence):
    df=raw.copy()
    df["Member_number"]=df["Member_number"].astype(str).str.strip()
    df["itemDescription"]=df["itemDescription"].astype(str).str.strip()
    df["Date"]=pd.to_datetime(df["Date"],dayfirst=True,errors="coerce")
    invalid=int(df["Date"].isna().sum())
    df=df.dropna(subset=["Date"]).copy()
    df["Basket_ID"]=df["Member_number"]+"_"+df["Date"].dt.strftime("%Y-%m-%d")

    ref=df["Date"].max()
    freq=df.groupby("Member_number")["Basket_ID"].nunique().reset_index(name="Frequency")
    items=df.groupby("Member_number").size().reset_index(name="Total_Items")
    diversity=df.groupby("Member_number")["itemDescription"].nunique().reset_index(name="Product_Diversity")
    last=df.groupby("Member_number")["Date"].max().reset_index(name="Last_Purchase")
    last["Recency"]=(ref-last["Last_Purchase"]).dt.days
    cf=freq.merge(items,on="Member_number").merge(diversity,on="Member_number").merge(last[["Member_number","Recency"]],on="Member_number")

    scaler=StandardScaler()
    X=scaler.fit_transform(cf[FEATURES])
    maxk=min(10,len(cf)-1)
    ks=list(range(2,maxk+1))
    inertia=[]; sil=[]
    for kk in ks:
        m=KMeans(n_clusters=kk,random_state=42,n_init=10)
        lab=m.fit_predict(X); inertia.append(m.inertia_); sil.append(silhouette_score(X,lab))
    k=min(int(k),maxk)
    model=KMeans(n_clusters=k,random_state=42,n_init=10)
    cf["Cluster"]=model.fit_predict(X)
    selected_sil=silhouette_score(X,cf["Cluster"])
    profile=cf.groupby("Cluster")[FEATURES].mean().round(2)
    profile["Customer_Count"]=cf["Cluster"].value_counts().sort_index()

    pca=PCA(n_components=2,random_state=42)
    z=pca.fit_transform(X)
    pca_df=pd.DataFrame({"PC1":z[:,0],"PC2":z[:,1],"Cluster":cf["Cluster"].astype(str),"Member_number":cf["Member_number"]})

    b=baskets(df).merge(cf[["Member_number","Cluster"]],on="Member_number",how="left")
    rules={}; product_freq={}
    for c in sorted(cf["Cluster"].unique()):
        enc=onehot(b[b["Cluster"]==c])
        product_freq[int(c)]=enc.sum().sort_values(ascending=False) if not enc.empty else pd.Series(dtype=float)
        if enc.empty: rules[int(c)]=pd.DataFrame(); continue
        fi=apriori(enc,min_support=float(support),use_colnames=True)
        if fi.empty: rules[int(c)]=pd.DataFrame(); continue
        try: rules[int(c)]=association_rules(fi,metric="confidence",min_threshold=float(confidence))
        except Exception: rules[int(c)]=pd.DataFrame()
    return dict(df=df,invalid=invalid,cf=cf,profile=profile,basket=b,rules=rules,
                product_freq=product_freq,ks=ks,inertia=inertia,sil=sil,
                selected_sil=selected_sil,pca=pca_df)

def cluster_interpret(profile,c):
    r=profile.loc[c]; avg=profile[FEATURES].mean()
    high=[]
    if r.Frequency>avg.Frequency: high.append("higher transaction frequency")
    if r.Total_Items>avg.Total_Items: high.append("more items purchased")
    if r.Product_Diversity>avg.Product_Diversity: high.append("greater product diversity")
    recent=r.Recency<avg.Recency
    if len(high)>=2 and recent:
        return f"Cluster {c} shows relatively higher purchasing activity, with {', '.join(high)} and a more recent purchasing pattern."
    if len(high)>=2:
        return f"Cluster {c} shows stronger purchasing intensity through {', '.join(high)}, while recency is comparatively higher."
    if recent:
        return f"Cluster {c} has a relatively recent purchasing pattern, although its other activity indicators are comparatively lower."
    return f"Cluster {c} represents a comparatively less active purchasing pattern based on the customer-level feature profile."

# Sidebar
with st.sidebar:
    st.markdown('<div class="brand-title">🛒 Supermarket Analytics</div><div class="brand-sub">Customer Segmentation × Market Basket Analysis</div>',unsafe_allow_html=True)
    st.markdown("---")
    page=st.radio("DASHBOARD",["🏠 Overview","👥 Customer Segmentation","🛍️ Product Patterns","🔗 Association Rules","💡 Key Findings","📋 Data Explorer"])
    st.markdown("---")
    st.markdown("### ⚙️ Analysis Controls")
    k=st.selectbox("Number of clusters (K)",list(range(2,7)),index=0)
    support=st.number_input("Minimum support",0.0001,0.5,0.003,0.001,format="%.4f")
    confidence=st.number_input("Minimum confidence",0.01,1.0,0.10,0.05,format="%.2f")
    st.caption("Default: K=2 • support=0.003 • confidence=0.10")
    st.markdown("---")
    uploaded=st.file_uploader("Optional: replace dataset",type=["csv"])

path=find_dataset()
try:
    if uploaded is not None:
        raw=pd.read_csv(uploaded,encoding="utf-8-sig")
        source="Uploaded CSV"
    elif path is not None:
        raw=pd.read_csv(path,encoding="utf-8-sig")
        source=path.name
    else:
        st.error("Dataset not found. Please make sure the CSV file is stored inside the dataset/ folder.")
        st.stop()
except Exception as e:
    st.error(f"The dataset could not be read: {e}"); st.stop()

missing=[c for c in REQ if c not in raw.columns]
if missing:
    st.error("Kolom yang belum tersedia: "+", ".join(missing)); st.stop()

with st.spinner("Menganalisis data transaksi..."):
    R=analyze(raw,k,support,confidence)

df,cf,profile,basket,rules=R["df"],R["cf"],R["profile"],R["basket"],R["rules"]

st.markdown("""
<div class="hero">
<div class="hero-badge">DATA MINING & VISUALIZATION • FINAL PROJECT</div>
<h1>Supermarket Customer Analytics Dashboard</h1>
<p>Explore customer characteristics and purchasing patterns through K-Means customer segmentation and association rule mining on supermarket transaction data.</p>
</div>
""",unsafe_allow_html=True)

if page=="🏠 Overview":
    st.markdown('<div class="section-kicker">Executive overview</div><div class="section-title">A clear view of the supermarket customer base</div><div class="section-subtitle">Customer characteristics are summarized first, then connected to product purchasing patterns.</div>',unsafe_allow_html=True)
    total_rules=sum(len(v) for v in rules.values())
    cols=st.columns(5)
    for col,(lab,val,note) in zip(cols,[("Customers",fmt(cf.Member_number.nunique()),"unique customers"),("Baskets",fmt(len(basket)),"customer-date baskets"),("Products",fmt(df.itemDescription.nunique()),"unique products"),("Clusters",str(k),"K-Means segments"),("Rules",fmt(total_rules),"association rules")]):
        with col: metric(lab,val,note)
    st.markdown("### 📊 Customer & Product Snapshot")
    a,b=st.columns(2)
    counts=cf.Cluster.value_counts().sort_index().reset_index(); counts.columns=["Cluster","Customers"]; counts["Cluster"]=counts.Cluster.astype(str)
    with a:
        fig=style_fig(px.bar(counts,x="Cluster",y="Customers",text="Customers",title="Customer Distribution by Cluster"))
        fig.update_traces(textposition="outside"); st.plotly_chart(fig,use_container_width=True)
    with b:
        top=df.itemDescription.value_counts().head(10).sort_values().reset_index(); top.columns=["Product","Occurrences"]
        st.plotly_chart(style_fig(px.bar(top,x="Occurrences",y="Product",orientation="h",title="Top 10 Frequently Recorded Products")),use_container_width=True)
    active=int(profile.sort_values(["Frequency","Total_Items","Product_Diversity"],ascending=False).index[0])
    insight(f"Most active segment: Cluster {active}",cluster_interpret(profile,active))
    insight("Clustering quality",f"K={k} produces a Silhouette Score of {R['selected_sil']:.3f}.")
    if R["invalid"]: st.caption(f"{R['invalid']:,} rows with invalid dates were excluded during preprocessing.")

elif page=="👥 Customer Segmentation":
    st.markdown('<div class="section-kicker">Customer segmentation</div><div class="section-title">Who are the different customer segments?</div><div class="section-subtitle">K-Means uses Frequency, Total Items, Product Diversity, and Recency at customer level.</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: metric("Selected K",str(k),"number of segments")
    with b: metric("Silhouette",f"{R['selected_sil']:.3f}","cluster separation")
    with c: metric("Features","4","customer-level variables")
    a,b=st.columns(2)
    with a:
        ed=pd.DataFrame({"K":R["ks"],"Inertia":R["inertia"]})
        st.plotly_chart(style_fig(px.line(ed,x="K",y="Inertia",markers=True,title="Elbow Method")),use_container_width=True)
    with b:
        sd=pd.DataFrame({"K":R["ks"],"Silhouette":R["sil"]})
        fig=px.line(sd,x="K",y="Silhouette",markers=True,title="Silhouette Score by K")
        fig.add_vline(x=k,line_dash="dash",annotation_text=f"K={k}")
        st.plotly_chart(style_fig(fig),use_container_width=True)
    st.markdown("### 🗺️ Customer Segments in PCA Space")
    st.plotly_chart(style_fig(px.scatter(R["pca"],x="PC1",y="PC2",color="Cluster",hover_data=["Member_number"],title="2D PCA Projection"),460),use_container_width=True)
    st.markdown("### 📋 Cluster Profile")
    st.dataframe(profile.reset_index(),use_container_width=True,hide_index=True)
    for c in profile.index: insight(f"Cluster {int(c)}",cluster_interpret(profile,c))
    st.download_button("⬇️ Download Cluster Profile",profile.reset_index().to_csv(index=False).encode(),file_name="cluster_profile.csv",mime="text/csv")

elif page=="🛍️ Product Patterns":
    st.markdown('<div class="section-kicker">Product patterns</div><div class="section-title">What do customers put in their baskets?</div><div class="section-subtitle">Explore product frequency and basket composition across customer segments.</div>',unsafe_allow_html=True)
    c=st.selectbox("Select customer cluster",sorted(cf.Cluster.unique()))
    cb=basket[basket.Cluster==c]; rows=df.merge(cf[["Member_number","Cluster"]],on="Member_number"); rows=rows[rows.Cluster==c]
    top=rows.itemDescription.value_counts().head(12).sort_values().reset_index(); top.columns=["Product","Occurrences"]
    sizes=cb.Items.apply(len)
    a,b,d=st.columns(3)
    with a: metric("Baskets",fmt(len(cb)),f"Cluster {c}")
    with b: metric("Avg. Items / Basket",fmt(sizes.mean(),2),"basket composition")
    with d: metric("Median Items / Basket",fmt(sizes.median(),2),"basket composition")
    a,b=st.columns([1.1,1])
    with a: st.plotly_chart(style_fig(px.bar(top,x="Occurrences",y="Product",orientation="h",title=f"Top Products — Cluster {c}"),430),use_container_width=True)
    with b: st.plotly_chart(style_fig(px.histogram(sizes,nbins=20,title=f"Basket Size Distribution — Cluster {c}"),430),use_container_width=True)
    insight(f"Cluster {c} basket profile",f"The selected segment has an average of {sizes.mean():.2f} items per basket and a median of {sizes.median():.2f}. The most frequently recorded product is {top.iloc[-1].Product}.")

elif page=="🔗 Association Rules":
    st.markdown('<div class="section-kicker">Market basket analysis</div><div class="section-title">Which products tend to appear together?</div><div class="section-subtitle">Association rules are mined separately for each customer segment.</div>',unsafe_allow_html=True)
    available=[c for c,v in rules.items() if not v.empty]
    if not available:
        st.warning("No association rules were generated. Try lowering support or confidence.")
    else:
        c=st.selectbox("Select cluster",available)
        rr=rules[c].copy(); rr["Antecedent"]=rr.antecedents.apply(rule_text); rr["Consequent"]=rr.consequents.apply(rule_text); rr["Rule"]=rr.Antecedent+" → "+rr.Consequent
        rr=rr.sort_values(["lift","confidence","support"],ascending=False)
        a,b,d=st.columns(3)
        with a: metric("Rules",fmt(len(rr)),f"Cluster {c}")
        with b: metric("Best Lift",fmt(rr.lift.max(),2),"strongest association")
        with d: metric("Avg. Confidence",f"{rr.confidence.mean():.1%}","rule reliability")
        st.plotly_chart(style_fig(px.scatter(rr,x="support",y="confidence",size="lift",hover_name="Rule",title=f"Association Rules — Cluster {c}"),430),use_container_width=True)
        show=rr[["Rule","support","confidence","lift"]].head(20).copy()
        show.columns=["Rule","Support","Confidence","Lift"]
        show["Support"]=show.Support.map(lambda x:f"{x:.3%}"); show["Confidence"]=show.Confidence.map(lambda x:f"{x:.1%}"); show["Lift"]=show.Lift.map(lambda x:f"{x:.2f}")
        st.dataframe(show,use_container_width=True,hide_index=True)
        best=rr.iloc[0]
        insight("Strongest observed association",f"{best.Antecedent} → {best.Consequent} has support {best.support:.3%}, confidence {best.confidence:.1%}, and lift {best.lift:.2f}.")
        st.download_button("⬇️ Download Association Rules",rr[["Antecedent","Consequent","support","confidence","lift"]].to_csv(index=False).encode(),file_name=f"association_rules_cluster_{c}.csv",mime="text/csv")

elif page=="💡 Key Findings":
    st.markdown('<div class="section-kicker">Interpretation</div><div class="section-title">From numbers to meaningful findings</div><div class="section-subtitle">A concise interpretation of customer segments and purchasing patterns.</div>',unsafe_allow_html=True)
    active=int(profile.sort_values(["Frequency","Total_Items","Product_Diversity"],ascending=False).index[0])
    largest=int(profile.Customer_Count.idxmax())
    insight("1. Customer segmentation",cluster_interpret(profile,active))
    insight("2. Largest customer segment",f"Cluster {largest} contains the largest number of customers ({int(profile.loc[largest,'Customer_Count']):,}).")
    allr=[]
    for c,v in rules.items():
        if not v.empty:
            x=v.copy(); x["Cluster"]=c; allr.append(x)
    if allr:
        z=pd.concat(allr,ignore_index=True).sort_values("lift",ascending=False).iloc[0]
        insight("3. Product association",f"The strongest observed rule is {rule_text(z.antecedents)} → {rule_text(z.consequents)} in Cluster {int(z.Cluster)}, with lift {z.lift:.2f}.")
    else:
        insight("3. Product association","No rule passed the current thresholds. Lower support or confidence to explore more relationships.")
    st.markdown("### 📌 Feature Definitions")
    st.dataframe(pd.DataFrame({"Feature":FEATURES,"Meaning":["Number of distinct customer-date baskets","Total transaction records/items associated with the customer","Number of unique products purchased","Days since the customer's latest purchase"]}),use_container_width=True,hide_index=True)

else:
    st.markdown('<div class="section-kicker">Data explorer</div><div class="section-title">Explore the underlying transaction data</div><div class="section-subtitle">The dashboard uses Member_number, Date, and itemDescription.</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: metric("Rows",fmt(len(df)),"valid transaction records")
    with b: metric("Customers",fmt(df.Member_number.nunique()),"unique members")
    with c: metric("Products",fmt(df.itemDescription.nunique()),"unique products")
    st.markdown("### Dataset Preview")
    st.dataframe(df[["Member_number","Date","itemDescription"]].head(100),use_container_width=True,hide_index=True)
    st.markdown("### Customer Features")
    st.dataframe(cf.head(100),use_container_width=True,hide_index=True)
    st.download_button("⬇️ Download Customer Features",cf.to_csv(index=False).encode(),file_name="customer_features_clustered.csv",mime="text/csv")

st.markdown('<div class="footer">Supermarket Customer Analytics • K-Means Clustering × Association Rule Mining</div>',unsafe_allow_html=True)

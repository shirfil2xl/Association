import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth, association_rules
from scipy.sparse import csr_matrix
from pyvis.network import Network
import io
import tempfile
import os

st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Market Basket Analysis")
st.markdown("Upload your transaction CSV, set your parameters, and discover item associations.")

# ── Sidebar — configuration ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Column Names")
    transaction_col = st.text_input("Transaction ID column", value="TransactionID")
    item_col        = st.text_input("Item column", value="Item")

    st.subheader("Parameters")
    min_support_count = st.number_input(
        "Min Support Count (transactions)",
        min_value=1, value=50, step=1,
        help="Minimum number of transactions an itemset must appear in."
    )
    min_confidence = st.slider(
        "Min Confidence", 0.01, 1.0, 0.30, 0.01,
        help="How often the rule is correct when antecedent is present."
    )
    min_lift = st.slider(
        "Min Lift", 0.1, 20.0, 1.0, 0.1,
        help="Lift > 1 means items appear together more than by chance."
    )

    st.subheader("Affinity Graph")
    top_n_rules = st.number_input(
        "Top N rules to display", min_value=5, max_value=500, value=50, step=5
    )
    lift_filter = st.number_input(
        "Min Lift for graph", min_value=0.1, value=1.0, step=0.1
    )

# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📂 Upload your transaction CSV", type=["csv"])

if uploaded_file:
    # ── Load ──────────────────────────────────────────────────────────────────
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    if transaction_col not in df.columns or item_col not in df.columns:
        st.error(f"Columns **{transaction_col}** and **{item_col}** not found. "
                 f"Available columns: {list(df.columns)}")
        st.stop()

    df[transaction_col] = df[transaction_col].astype(str).str.strip()
    df[item_col]        = df[item_col].astype(str).str.strip().str.title()

    total_transactions = df[transaction_col].nunique()
    total_items        = df[item_col].nunique()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows",         f"{len(df):,}")
    col2.metric("Unique Transactions", f"{total_transactions:,}")
    col3.metric("Unique Items",        f"{total_items:,}")

    with st.expander("Preview data"):
        st.dataframe(df.head(20))

    # ── Run analysis ──────────────────────────────────────────────────────────
    if st.button("🚀 Run Analysis", type="primary"):

        min_support = min_support_count / total_transactions

        with st.spinner("Building sparse item matrix…"):
            basket    = df.groupby(transaction_col)[item_col].apply(list)
            all_items = sorted(df[item_col].unique())
            item_idx  = {item: i for i, item in enumerate(all_items)}
            n_items   = len(all_items)
            n_tx      = len(basket)

            rows, cols = [], []
            for r, items in enumerate(basket):
                for item in set(items):
                    rows.append(r)
                    cols.append(item_idx[item])

            sparse = csr_matrix(
                ([True] * len(rows), (rows, cols)),
                shape=(n_tx, n_items), dtype=bool
            )
            basket_df = pd.DataFrame.sparse.from_spmatrix(sparse, columns=all_items)

        with st.spinner("Running FP-Growth…"):
            try:
                frequent_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
            except Exception as e:
                st.error(f"FP-Growth failed: {e}")
                st.stop()

            frequent_itemsets["length"]        = frequent_itemsets["itemsets"].apply(len)
            frequent_itemsets["support_count"] = (frequent_itemsets["support"] * total_transactions).round().astype(int)
            frequent_itemsets = frequent_itemsets.sort_values("support", ascending=False)

        if frequent_itemsets.empty:
            st.warning("No frequent itemsets found. Try lowering the Min Support Count.")
            st.stop()

        with st.spinner("Generating association rules…"):
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
            rules = rules[rules["lift"] >= min_lift].copy()
            rules["support_count"] = (rules["support"] * total_transactions).round().astype(int)
            rules["antecedents"]   = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
            rules["consequents"]   = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
            rules = rules[["antecedents", "consequents", "support_count", "support", "confidence", "lift", "leverage", "conviction"]]
            rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
            rules[["support", "confidence", "lift", "leverage", "conviction"]] = \
                rules[["support", "confidence", "lift", "leverage", "conviction"]].round(4)

        st.success(f"✅ Found **{len(frequent_itemsets):,}** frequent itemsets and **{len(rules):,}** association rules.")

        # ── Tabs ──────────────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs(["📋 Rules", "📦 Frequent Itemsets", "🕸️ Affinity Graph"])

        with tab1:
            st.subheader(f"Association Rules ({len(rules):,})")
            search = st.text_input("🔍 Filter by item name")
            display_rules = rules[
                rules["antecedents"].str.contains(search, case=False) |
                rules["consequents"].str.contains(search, case=False)
            ] if search else rules
            st.dataframe(display_rules, use_container_width=True, height=500)

        with tab2:
            st.subheader(f"Frequent Itemsets ({len(frequent_itemsets):,})")
            fi_display = frequent_itemsets.copy()
            fi_display["itemsets"] = fi_display["itemsets"].apply(lambda x: ", ".join(sorted(x)))
            fi_display = fi_display[["itemsets", "support_count", "support", "length"]]
            st.dataframe(fi_display, use_container_width=True, height=500)

        with tab3:
            st.subheader("Interactive Affinity Graph")
            graph_rules = rules[rules["lift"] >= lift_filter].nlargest(top_n_rules, "lift")

            if graph_rules.empty:
                st.warning("No rules match the graph filters. Try lowering Min Lift for graph.")
            else:
                with st.spinner("Rendering affinity graph…"):
                    net = Network(
                        height="650px", width="100%",
                        bgcolor="#0f1117", font_color="white",
                        directed=True, cdn_resources="in_line"
                    )
                    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

                    all_nodes = set(graph_rules["antecedents"]).union(set(graph_rules["consequents"]))
                    for node in all_nodes:
                        net.add_node(node, label=node, color="#4fc3f7", size=20)

                    max_lift = graph_rules["lift"].max()
                    for _, row in graph_rules.iterrows():
                        width = 1 + (row["lift"] / max_lift) * 9
                        net.add_edge(
                            row["antecedents"], row["consequents"],
                            value=width,
                            title=f"Lift: {row['lift']}  |  Conf: {row['confidence']}  |  Count: {row['support_count']:,}",
                            color=f"rgba(255,{max(0, 200 - int(row['lift'] * 20))},50,0.8)"
                        )

                    html = net.generate_html()
                    st.components.v1.html(html, height=670, scrolling=False)

        # ── Download ──────────────────────────────────────────────────────────
        st.divider()
        st.subheader("💾 Download Results")

        fi_export = frequent_itemsets.copy()
        fi_export["itemsets"] = fi_export["itemsets"].apply(lambda x: ", ".join(sorted(x)))
        fi_export = fi_export[["itemsets", "support_count", "support", "length"]]

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            rules.to_excel(writer, sheet_name="Association Rules", index=False)
            fi_export.to_excel(writer, sheet_name="Frequent Itemsets", index=False)
        buffer.seek(0)

        st.download_button(
            label="⬇️ Download Excel Results",
            data=buffer,
            file_name="market_basket_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

else:
    st.info("👆 Upload a CSV file to get started. Expected columns: `TransactionID`, `Item`")
    st.markdown("""
    **Example CSV format:**
    ```
    TransactionID,Item
    T001,Milk
    T001,Bread
    T001,Butter
    T002,Eggs
    T002,Milk
    ```
    """)

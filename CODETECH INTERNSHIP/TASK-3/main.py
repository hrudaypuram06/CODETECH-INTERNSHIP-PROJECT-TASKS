"""
=============================================================================
TASK 3 – COMPACT SALES DASHBOARD
=============================================================================
"""
import pandas as pd, plotly.express as px, plotly.graph_objects as go, dash, os
from dash import dcc, html, Input, Output, dash_table

# 1. DATA & STYLE
PATH = os.path.join(os.path.dirname(__file__), "sales_data.csv")
df = pd.read_csv(PATH, parse_dates=["date"])
df["month"] = df["date"].dt.strftime("%Y-%m")

df["rev_scaled"] = df["revenue"] / 1000
C = {"bg":"#0f1117", "card":"#1a1d2e", "acc":"#6c63ff", "txt":"#e8eaf6", "sub":"#8892b0", "brd":"#2d3154"}
L = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=C["txt"], size=10), margin=dict(l=10,r=10,t=30,b=10))

# 2. UI COMPONENTS
def box(id, flex="1"): return html.Div(dcc.Graph(id=id, config={'displayModeBar':False}), style={"flex":flex, "background":C["card"], "borderRadius":"10px", "border":f"1px solid {C['brd']}"})

app = dash.Dash(__name__, title="Sales Dashboard")
app.layout = html.Div(style={"background":C["bg"],"color":C["txt"],"padding":"20px","fontFamily":"Inter"}, children=[
    html.H1("SALES CONSOLE", style={"margin":"0","fontWeight":"900"}),
    html.Div(style={"display":"flex","gap":"10px","padding":"15px 0"}, children=[
        dcc.Dropdown(id=f"f-{k}", options=[{"label":i,"value":i} for i in ["All"]+sorted(df[k].unique().tolist())], value="All", 
                     style={"flex":"1","background":C["card"],"color":C["txt"]}) for k in ["product", "region", "salesperson"]
    ]),
    html.Div(id="kpi-row", style={"display":"flex","gap":"10px","marginBottom":"10px"}),
    html.Div(style={"display":"flex","gap":"10px","marginBottom":"10px"}, children=[box("g-trend","2"), box("g-prod")]),
    html.Div(style={"display":"flex","gap":"10px","marginBottom":"10px"}, children=[box("g-reg"), box("g-scat","1.5"), box("g-staff")]),
    dash_table.DataTable(id="table", page_size=8, style_header={"background":C["card"],"color":C["acc"]}, style_cell={"background":C["bg"],"color":C["txt"],"fontSize":"0.7rem"})
])

# 3. LOGIC
@app.callback(
    [Output("kpi-row","children"), Output("g-trend","figure"), Output("g-prod","figure"), 
     Output("g-reg","figure"), Output("g-scat","figure"), Output("g-staff","figure"), Output("table","data")],
    [Input(f"f-{k}","value") for k in ["product", "region", "salesperson"]]
)
def update(p, r, s):
    m = pd.Series(True, index=df.index)
    if p!="All": m &= df["product"]==p
    if r!="All": m &= df["region"]==r
    if s!="All": m &= df["salesperson"]==s
    d = df[m]
    
    if d.empty: return [html.P("No Data")], go.Figure(), go.Figure(), go.Figure(), go.Figure(), go.Figure(), []
    
    kpis = [html.Div([html.Small(n), html.H3(v)], style={"flex":"1","background":C["card"],"padding":"10px","borderRadius":"8px","border":f"1px solid {C['brd']}"}) 
            for n,v in [("REV",f"${d.revenue.sum()/1e3:.1f}k"), ("UNITS",f"{d.units_sold.sum():,}"), ("MARGIN",f"{d.profit_margin.mean()*100:.1f}%")]]
    
    # Graphs
    f_t = px.line(d.groupby("month")["revenue"].sum().reset_index(), x="month", y="revenue").update_layout(**L, title="Monthly Revenue")
    f_p = px.bar(d.groupby("product")["revenue"].sum().reset_index(), x="revenue", y="product", orientation='h').update_layout(**L, title="By Product")
    f_r = px.pie(d, values="revenue", names="region", hole=.4).update_layout(**L, title="By Region")
    f_s = px.scatter(d, x="units_sold", y="revenue", color="product").update_layout(**L, title="Units vs Rev")
    f_st= px.bar(d.groupby("salesperson")["revenue"].sum().reset_index(), x="salesperson", y="revenue").update_layout(**L, title="Staff")
    
    return kpis, f_t, f_p, f_r, f_s, f_st, d.to_dict('records')

if __name__ == "__main__":
    app.run(debug=False, port=8050)

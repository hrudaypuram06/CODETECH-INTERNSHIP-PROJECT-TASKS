"""
=============================================================================
TASK 4 – COMPACT SENTIMENT ANALYZER
=============================================================================
"""
import os, pandas as pd, numpy as np, nltk, re, dash
from dash import dcc, html, dash_table
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import plotly.express as px

# 1. SETUP & DATA
PATH = os.path.join(os.path.dirname(__file__), "sentiment_reviews.csv")
try: nltk.data.find('sentiment/vader_lexicon.zip')

except: nltk.download('vader_lexicon')

def load_data():
    if os.path.exists(PATH): return pd.read_csv(PATH)
    txts = [("Positive", "Excellent! 10/10 quality."), ("Negative", "Terrible, I regret this."), ("Neutral", "It's okay, nothing special.")]
    data = []
    for s, t in txts: data += [t] * 70
    np.random.shuffle(data)
    df = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-01")+pd.Timedelta(h*4, 'h') for h in range(len(data))], 
                       "category": [np.random.choice(["App","Home","Tech"]) for _ in range(len(data))], "review_text": data})
    df.to_csv(PATH, index=False); return df

df, sid = load_data(), SentimentIntensityAnalyzer()
df["score"] = df["review_text"].apply(lambda x: sid.polarity_scores(x)['compound'])
df["sentiment"] = df["score"].apply(lambda s: "Positive" if s>=0.05 else ("Negative" if s<=-0.05 else "Neutral"))

# 2. DESIGN
C = {"bg":"#05070a", "card":"#0f121a", "accent":"#00d4ff", "pos":"#43e8a0", "neg":"#ff6584", "neu":"#ffa94d", "text":"#e8eaf6"}
L = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=C["text"], family="Inter"), margin=dict(l=10,r=10,t=40,b=10))
M = {"Positive":C["pos"], "Negative":C["neg"], "Neutral":C["neu"]}

# 3. DASHBOARD
app = dash.Dash(__name__, title="Sentiment Dashboard")
app.layout = html.Div(style={"background":C["bg"],"color":C["text"],"padding":"30px","fontFamily":"Inter"}, children=[
    html.H1("SENTIMENT ENGINE", style={"fontSize":"2.5rem","fontWeight":"900","margin":"0"}),
    html.P("NLP: Clean → Score → View", style={"color":C["accent"],"marginBottom":"30px"}),
    
    html.Div(style={"display":"flex","gap":"15px","marginBottom":"20px"}, children=[
        html.Div([html.H3(f"{len(df[df['sentiment']==s])}", style={"color":C[k],"margin":"0"}), html.P(s)], 
                 style={"flex":"1","background":C["card"],"padding":"15px","borderRadius":"10px"}) 
        for s, k in [("Positive","pos"), ("Negative","neg"), ("Neutral","neu")]
    ]),

    html.Div(style={"display":"flex","gap":"20px","marginBottom":"20px"}, children=[
        dcc.Graph(figure=px.pie(df, names="sentiment", hole=.5, color="sentiment", color_discrete_map=M).update_layout(**L, title="Mix"), style={"flex":"1","background":C["card"]}),
        dcc.Graph(figure=px.histogram(df, x="category", color="sentiment", barmode='group', color_discrete_map=M).update_layout(**L, title="By Cat"), style={"flex":"1.5","background":C["card"]})
    ]),

    html.Div([
        dash_table.DataTable(data=df.to_dict('records'), columns=[{"name":i.title(),"id":i} for i in df.columns], page_size=10,
            style_table={"overflowX":"auto"},
            style_header={"backgroundColor":"#151921","color":C["accent"],"fontWeight":"bold"},
            style_cell={"backgroundColor":C["card"],"color":C["text"],"textAlign":"left","fontSize":"0.8rem"})
    ], style={"padding":"20px","background":C["card"],"borderRadius":"10px"})
])

if __name__ == "__main__":
    app.run(debug=False, port=8051)

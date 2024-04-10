import pandas as pd

def summarize_df(df):
    summary = pd.DataFrame(df.describe())
    pres_summary = (
        summary.style.background_gradient()
        .set_table_attributes("style = 'display: inline'")
        .set_caption("Statistics of the Dataset")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px")]}])
    )
    display(pres_summary)
    return summary
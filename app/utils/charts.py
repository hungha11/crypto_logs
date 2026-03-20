import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def build_regime_timeline(regime_df, regime_flags):
    """Build interactive regime timeline with price on top."""
    fig = go.Figure()
    
    # Add BTC price
    fig.add_trace(go.Scatter(
        x=regime_df["block_height"],
        y=regime_df["mean_btc_price"],
        name="BTC Price",
        line=dict(color="#333", width=1.5),
        yaxis="y1"
    ))
    
    # Add regimes as colored bands (using bar traces for strip-like appearance)
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
    labels = ["Bull", "High Vol", "High Activity", "High Fee", "Concentrated"]
    
    for i, (flag, color, label) in enumerate(zip(regime_flags, colors, labels)):
        active_mask = regime_df[flag] == 1
        if active_mask.any():
            fig.add_trace(go.Bar(
                x=regime_df.loc[active_mask, "block_height"],
                y=[1] * active_mask.sum(),
                name=label,
                marker_color=color,
                opacity=0.6,
                yaxis=f"y{i+2}",
                width=1,
                hoverinfo="name+x"
            ))

    # Layout configuration
    layout_update = {
        "height": 600,
        "showlegend": True,
        "xaxis": dict(title="Block Height", domain=[0.1, 1]),
        "yaxis1": dict(title="BTC Price", side="right"),
    }
    
    # Configure 5 mini-axes for regime strips
    for i in range(5):
        layout_update[f"yaxis{i+2}"] = dict(
            range=[0, 1],
            showticklabels=False,
            showgrid=False,
            fixedrange=True,
            overlaying="y" if i > 0 else None,
            domain=[0, 0.05 + 0.05*i] if i == 0 else [0.06*i, 0.06*(i+1)],
            anchor="free",
            position=0.08
        )
    
    # Adjust yaxis1 (price) domain to leave room for strips
    layout_update["yaxis1"]["domain"] = [0.35, 1]
    
    fig.update_layout(**layout_update)
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    
    return fig

def build_bridge_heatmap(bridge_df):
    """Build interactive heatmap for the bridge matrix."""
    display_cols = {
        "is_bull_response_intensity": "Bull",
        "is_high_vol_response_intensity": "High Vol",
        "is_high_activity_response_intensity": "High Activity",
        "is_high_fee_response_intensity": "High Fee",
        "is_concentrated_response_intensity": "Concentrated",
    }
    bridge_display = bridge_df.rename(columns=display_cols)
    
    fig = px.imshow(
        bridge_display,
        labels=dict(x="Market Regime", y="Entity Segment", color="Response Intensity"),
        x=bridge_display.columns,
        y=bridge_display.index,
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        text_auto=".3f",
        aspect="auto"
    )
    
    fig.update_layout(
        title="Micro-Macro Bridge: Regime Response Mapping",
        coloraxis_colorbar=dict(title="RI"),
        height=400
    )
    
    return fig

def build_segment_distribution(taxonomy_df):
    """Build bar chart for segment distribution."""
    counts = taxonomy_df["segment"].value_counts().reset_index()
    counts.columns = ["segment", "count"]
    
    colors_map = {
        "Dust / Inactive": "#bdc3c7",
        "One-Time Receiver": "#95a5a6",
        "One-Time Spender": "#7f8c8d",
        "Miner / Coinbase": "#f1c40f",
        "Saver / Accumulator": "#2ecc71",
        "Flow-Through / Intermediary": "#3498db",
        "General Multi-Block": "#e74c3c",
    }
    
    fig = px.bar(
        counts,
        y="segment",
        x="count",
        orientation="h",
        color="segment",
        color_discrete_map=colors_map,
        text="count",
    )
    
    fig.update_layout(
        title="Behavioral Taxonomy: Entity Segments",
        xaxis_title="Entity Count",
        yaxis_title=None,
        showlegend=False,
        height=400
    )
    
    return fig

def build_radar_chart(features_row):
    """Build radar chart for entity shape features."""
    categories = ["Flow Balance", "Turnover", "Passthrough", "Activity"]
    # Normalize features for radar visibility if needed
    values = [
        (features_row["flow_balance_ratio"] + 1) / 2, # -1 to 1 -> 0 to 1
        min(features_row["turnover_ratio"], 1.0),
        features_row["passthrough_score"],
        min(features_row["tx_per_active_day"] / 5, 1.0) # Scaled for radar
    ]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        marker=dict(color="#3498db")
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        title="Entity Shape Profile",
        height=350,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    return fig

def build_entity_ri_bar(profile_row):
    """Build bar chart for entity regime response intensity."""
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    labels = ["Bull", "High Vol", "High Activity", "High Fee", "Concentrated"]
    values = [profile_row[f"{flag}_response_intensity"] for flag in regime_flags]
    
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in values]
    
    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="auto"
    ))
    
    fig.update_layout(
        title="Regime Response Intensity (RI)",
        yaxis_title="RI Value",
        height=350,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    return fig

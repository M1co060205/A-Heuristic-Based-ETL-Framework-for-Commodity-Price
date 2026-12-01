#!/usr/bin/env python3
"""
Interactive Commodity Price Time-Series Dashboard
Creates an interactive Plotly dashboard for visualizing commodity price trends
"""

import os
import sys
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple

# Configuration
CONFIG = {
    'input_file': 'output/commodity_prices.csv',
    'output_file': 'output/price_dashboard.html',
    'default_category': None,
    'default_commodity': None
}


def load_data() -> pd.DataFrame:
    """
    Load and prepare the cleaned price data
    Returns cleaned DataFrame ready for visualization
    """
    input_path = Path(CONFIG['input_file'])
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    try:
        # Load the data
        df = pd.read_csv(input_path)
        
        # Data cleaning and preparation
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date', 'price'])
        
        # Clean commodity names
        df['commodity'] = df['commodity'].astype(str).str.strip()
        df['category'] = df['category'].astype(str).str.strip()
        df['specification'] = df['specification'].fillna('').astype(str).str.strip()
        
        # Create unique display name combining commodity + specification
        # This ensures items like "Chicken Breast, Local (Magnolia)" are distinct from
        # "Chicken Breast, Local (Bounty Fresh)"
        def create_display_name(row):
            spec = row['specification']
            if spec and spec != 'nan' and spec != '':
                return f"{row['commodity']} ({spec})"
            return row['commodity']
        
        df['display_name'] = df.apply(create_display_name, axis=1)
        
        # Remove any rows with invalid prices
        df = df[df['price'] > 0]
        
        # Sort by date
        df = df.sort_values('date')
        
        print(f"Loaded {len(df)} records from {len(df['date'].unique())} unique dates")
        print(f"Categories: {df['category'].nunique()}")
        print(f"Unique items (commodity + spec): {df['display_name'].nunique()}")
        
        return df
        
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        sys.exit(1)


def get_unique_categories(df: pd.DataFrame) -> List[str]:
    """Get sorted list of unique categories"""
    return sorted(df['category'].unique().tolist())


def get_commodities_for_category(df: pd.DataFrame, category: str) -> List[str]:
    """Get unique display names (commodity + spec) for a specific category"""
    return sorted(df[df['category'] == category]['display_name'].unique().tolist())


def create_dashboard(df: pd.DataFrame) -> go.Figure:
    """
    Create the interactive dashboard with dropdown menus
    """
    # Get unique categories and commodities
    categories = get_unique_categories(df)
    
    # Set default category and commodity
    if categories:
        default_category = categories[0] if CONFIG['default_category'] is None else CONFIG['default_category']
        commodities = get_commodities_for_category(df, default_category)
        default_commodity = commodities[0] if commodities and CONFIG['default_commodity'] is None else CONFIG['default_commodity']
    else:
        default_category = None
        default_commodity = None
        commodities = []
    
    # Filter data for default selection
    if default_category and default_commodity:
        filtered_df = df[(df['category'] == default_category) & (df['display_name'] == default_commodity)]
    else:
        filtered_df = df.head(0)  # Empty DataFrame
    
    # Create the main time series chart
    fig = go.Figure()
    
    if not filtered_df.empty:
        fig.add_trace(go.Scatter(
            x=filtered_df['date'],
            y=filtered_df['price'],
            mode='lines+markers',
            name=default_commodity,
            line=dict(width=3, color='#1f77b4'),
            marker=dict(size=8, color='#1f77b4'),
            hovertemplate='<b>%{fullData.name}</b><br>' +
                         'Date: %{x}<br>' +
                         'Price: ₱%{y:.2f}<br>' +
                         '<extra></extra>'
        ))
    
    # Update layout with dropdown menus
    fig.update_layout(
        title={
            'text': 'Commodity Price Time-Series Dashboard',
            'x': 0.5,
            'font': {'size': 24, 'family': 'Arial, sans-serif'}
        },
        xaxis_title='Date',
        yaxis_title='Price (₱)',
        hovermode='x unified',
        template='plotly_white',
        height=600,
        font=dict(family="Arial, sans-serif", size=12),
        updatemenus=[
            # Category dropdown
            {
                'buttons': [
                    {
                        'label': cat,
                        'method': 'update',
                        'args': [
                            {'visible': [True] if cat == default_category else [False]},
                            {'title': f'Commodity Prices - {cat}'}
                        ]
                    } for cat in categories
                ],
                'direction': 'down',
                'showactive': True,
                'x': 0.1,
                'y': 1.15,
                'xanchor': 'left',
                'yanchor': 'top',
                'font': {'size': 14}
            },
            # Commodity dropdown (will be populated dynamically)
            {
                'buttons': [
                    {
                        'label': comm,
                        'method': 'update',
                        'args': [
                            {'y': [df[(df['category'] == default_category) & 
                                     (df['display_name'] == comm)]['price'].tolist()],
                             'x': [df[(df['category'] == default_category) & 
                                     (df['display_name'] == comm)]['date'].tolist()]},
                            {'title': f'{comm} Price Trend'}
                        ]
                    } for comm in commodities
                ],
                'direction': 'down',
                'showactive': True,
                'x': 0.3,
                'y': 1.15,
                'xanchor': 'left',
                'yanchor': 'top',
                'font': {'size': 14}
            }
        ]
    )
    
    # Add annotations for dropdown labels
    fig.add_annotation(
        x=0.05, y=1.2,
        text="Category:",
        showarrow=False,
        font=dict(size=14, family="Arial, sans-serif"),
        xref="paper", yref="paper"
    )
    
    fig.add_annotation(
        x=0.25, y=1.2,
        text="Commodity:",
        showarrow=False,
        font=dict(size=14, family="Arial, sans-serif"),
        xref="paper", yref="paper"
    )
    
    return fig


def create_advanced_dashboard(df: pd.DataFrame) -> go.Figure:
    """
    Create an advanced dashboard with multiple subplots and features
    """
    categories = get_unique_categories(df)
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Price Trend', 'Price Distribution', 'Monthly Average', 'Category Comparison'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # 1. Price Trend (top left)
    if categories:
        for category in categories[:3]:  # Show top 3 categories
            cat_data = df[df['category'] == category]
            if not cat_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=cat_data['date'],
                        y=cat_data['price'],
                        mode='lines+markers',
                        name=category,
                        line=dict(width=2),
                        opacity=0.7
                    ),
                    row=1, col=1
                )
    
    # 2. Price Distribution (top right)
    fig.add_trace(
        go.Box(
            y=df['price'],
            name='Price Distribution',
            boxpoints='outliers',
            marker_color='lightblue'
        ),
        row=1, col=2
    )
    
    # 3. Monthly Average (bottom left)
    df['month'] = df['date'].dt.to_period('M')
    monthly_avg = df.groupby('month')['price'].mean().reset_index()
    monthly_avg['month_str'] = monthly_avg['month'].astype(str)
    
    fig.add_trace(
        go.Bar(
            x=monthly_avg['month_str'],
            y=monthly_avg['price'],
            name='Monthly Average',
            marker_color='lightcoral'
        ),
        row=2, col=1
    )
    
    # 4. Category Comparison (bottom right)
    cat_avg = df.groupby('category')['price'].mean().sort_values(ascending=True)
    
    fig.add_trace(
        go.Bar(
            x=cat_avg.values,
            y=cat_avg.index,
            orientation='h',
            name='Category Average',
            marker_color='lightgreen'
        ),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        title={
            'text': 'Advanced Commodity Price Analytics Dashboard',
            'x': 0.5,
            'font': {'size': 20, 'family': 'Arial, sans-serif'}
        },
        height=800,
        showlegend=True,
        template='plotly_white',
        font=dict(family="Arial, sans-serif", size=10)
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Price (₱)", row=1, col=1)
    
    fig.update_yaxes(title_text="Price (₱)", row=1, col=2)
    
    fig.update_xaxes(title_text="Month", row=2, col=1)
    fig.update_yaxes(title_text="Average Price (₱)", row=2, col=1)
    
    fig.update_xaxes(title_text="Average Price (₱)", row=2, col=2)
    fig.update_yaxes(title_text="Category", row=2, col=2)
    
    return fig


def create_interactive_dashboard(df: pd.DataFrame) -> go.Figure:
    """
    Create a fully interactive dashboard with dynamic dropdowns
    """
    # Create the figure
    fig = go.Figure()
    
    # Add all data traces initially hidden
    categories = get_unique_categories(df)
    
    for category in categories:
        cat_data = df[df['category'] == category]
        display_names = cat_data['display_name'].unique()
        
        for display_name in display_names:
            item_data = cat_data[cat_data['display_name'] == display_name]
            
            fig.add_trace(go.Scatter(
                x=item_data['date'],
                y=item_data['price'],
                mode='lines+markers',
                name=f"{category} - {display_name}",
                visible=False,
                hovertemplate='<b>%{fullData.name}</b><br>' +
                             'Date: %{x}<br>' +
                             'Price: ₱%{y:.2f}<br>' +
                             '<extra></extra>'
            ))
    
    # Create dropdown menus
    category_buttons = []
    commodity_buttons = []
    
    # Category dropdown
    for i, category in enumerate(categories):
        # Create visibility array
        visibility = [False] * len(fig.data)
        for j, trace in enumerate(fig.data):
            if category in trace.name:
                visibility[j] = True
        
        category_buttons.append(
            dict(
                label=category,
                method="update",
                args=[{"visible": visibility},
                      {"title": f"{category} - Price Trends"}]
            )
        )
    
    # Update layout with dropdowns
    fig.update_layout(
        title={
            'text': 'Interactive Commodity Price Dashboard',
            'x': 0.5,
            'font': {'size': 24, 'family': 'Arial, sans-serif'}
        },
        xaxis_title='Date',
        yaxis_title='Price (₱)',
        hovermode='x unified',
        template='plotly_white',
        height=600,
        font=dict(family="Arial, sans-serif", size=12),
        updatemenus=[
            {
                'buttons': category_buttons,
                'direction': 'down',
                'showactive': True,
                'x': 0.1,
                'y': 1.15,
                'xanchor': 'left',
                'yanchor': 'top',
                'font': {'size': 14}
            }
        ]
    )
    
    # Add annotation for dropdown
    fig.add_annotation(
        x=0.05, y=1.2,
        text="Select Category:",
        showarrow=False,
        font=dict(size=14, family="Arial, sans-serif"),
        xref="paper", yref="paper"
    )
    
    return fig


def main():
    """
    Main function to create and save the dashboard
    """
    print("="*60)
    print("Creating Interactive Commodity Price Dashboard")
    print("="*60)
    
    # Load data
    print("Loading data...")
    df = load_data()
    
    # Create different types of dashboards
    print("Creating dashboards...")
    
    # Basic interactive dashboard
    basic_fig = create_dashboard(df)
    
    # Advanced dashboard with subplots
    advanced_fig = create_advanced_dashboard(df)
    
    # Fully interactive dashboard
    interactive_fig = create_interactive_dashboard(df)
    
    # Save dashboards
    output_path = Path(CONFIG['output_file'])
    output_path.parent.mkdir(exist_ok=True)
    
    # Save the interactive dashboard
    interactive_fig.write_html(str(output_path))
    print(f"Saved interactive dashboard to: {output_path}")
    
    # Also save an advanced version
    advanced_output = output_path.parent / "advanced_price_dashboard.html"
    advanced_fig.write_html(str(advanced_output))
    print(f"Saved advanced dashboard to: {advanced_output}")
    
    # Display the dashboard
    print("\nOpening dashboard in browser...")
    interactive_fig.show()
    
    print("="*60)
    print("Dashboard creation completed!")
    print("="*60)


if __name__ == "__main__":
    main()
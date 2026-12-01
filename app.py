"""
Commodity Price ETL Pipeline - Streamlit Application

A web application for processing market price PDFs, previewing data,
and visualizing commodity price trends.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from etl_wrapper import ETLWrapper, ETLResult, run_etl_pipeline

# =============================================================================
# Configuration
# =============================================================================

# Page configuration
st.set_page_config(
    page_title="Commodity Price ETL Pipeline",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DEFAULT_CSV = OUTPUT_DIR / "commodity_prices.csv"

# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    if 'processed_df' not in st.session_state:
        st.session_state.processed_df = None
    if 'csv_path' not in st.session_state:
        st.session_state.csv_path = None
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'log_messages' not in st.session_state:
        st.session_state.log_messages = []

init_session_state()

# =============================================================================
# Utility Functions
# =============================================================================

def load_existing_csv() -> Optional[pd.DataFrame]:
    """Load existing CSV file if available."""
    if DEFAULT_CSV.exists():
        df = pd.read_csv(DEFAULT_CSV)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        return df
    return None


def get_csv_download_data(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to CSV bytes for download."""
    return df.to_csv(index=False).encode('utf-8')


# =============================================================================
# Page: Home
# =============================================================================

def page_home():
    """Render the Home page."""
    st.title("Commodity Price ETL Pipeline")
    st.markdown("---")
    
    st.markdown("""
    ### Welcome to the Commodity Price ETL Application
    
    This application processes Department of Agriculture Daily Price Index PDFs 
    and extracts structured commodity price data.
    
    #### Features:
    - **Batch PDF Processing**: Upload multiple PDFs or select a local folder
    - **Data Preview**: View and explore the extracted data
    - **Time-Series Visualization**: Interactive charts with Plotly
    
    #### How to Use:
    1. Navigate to **Batch PDF Processing** to upload and process PDF files
    2. View the extracted data in **Data Preview**
    3. Explore trends in **Time-Series Visualization**
    
    ---
    """)
    
    # Show quick stats if data exists
    df = load_existing_csv()
    if df is not None and not df.empty:
        st.subheader("Current Data Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        
        with col2:
            unique_dates = df['date'].nunique()
            st.metric("Unique Dates", f"{unique_dates:,}")
        
        with col3:
            unique_commodities = df['commodity'].nunique()
            st.metric("Commodities", f"{unique_commodities:,}")
        
        with col4:
            categories = df['category'].nunique()
            st.metric("Categories", f"{categories:,}")
        
        # Date range
        if 'date' in df.columns:
            min_date = df['date'].min()
            max_date = df['date'].max()
            st.info(f"**Date Range:** {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
        
        # Category breakdown
        st.subheader("Records by Category")
        category_counts = df['category'].value_counts().reset_index()
        category_counts.columns = ['Category', 'Count']
        
        fig = px.bar(
            category_counts, 
            x='Category', 
            y='Count',
            color='Count',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available yet. Go to **Batch PDF Processing** to process PDF files.")


# =============================================================================
# Page: Batch PDF Processing
# =============================================================================

def page_batch_processing():
    """Render the Batch PDF Processing page."""
    st.title("Batch PDF Processing")
    st.markdown("---")
    
    st.markdown("""
    Upload PDF files or select a local folder to process. The ETL pipeline will:
    1. Extract text and tables from each PDF
    2. Classify and transform the data
    3. Clean and deduplicate records
    4. Save all data to a single CSV file
    """)
    
    # Processing mode selection
    mode = st.radio(
        "Select Processing Mode:",
        ["Upload PDF Files", "Select Local Folder"],
        horizontal=True
    )
    
    st.markdown("---")
    
    if mode == "Upload PDF Files":
        _handle_file_upload()
    else:
        _handle_folder_selection()
    
    # Show processing results
    if st.session_state.processing_complete:
        st.markdown("---")
        st.success("Processing Complete!")
        
        if st.session_state.processed_df is not None:
            st.subheader("Processing Summary")
            df = st.session_state.processed_df
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Records Extracted", f"{len(df):,}")
            with col2:
                st.metric("Unique Dates", f"{df['date'].nunique():,}")
            with col3:
                st.metric("Categories", f"{df['category'].nunique():,}")
            
            # Show log messages
            if st.session_state.log_messages:
                with st.expander("Processing Log", expanded=False):
                    for msg in st.session_state.log_messages[-50:]:  # Last 50 messages
                        st.text(msg)
            
            # Download button
            st.subheader("Download Results")
            csv_data = get_csv_download_data(df)
            st.download_button(
                label="Download CSV",
                data=csv_data,
                file_name="commodity_prices.csv",
                mime="text/csv",
                type="primary"
            )


def _handle_file_upload():
    """Handle PDF file upload processing."""
    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Select one or more PDF files to process"
    )
    
    if uploaded_files:
        st.info(f"**{len(uploaded_files)} file(s) selected**")
        
        # Show file list
        with st.expander("Selected Files", expanded=False):
            for f in uploaded_files:
                st.text(f"- {f.name} ({f.size / 1024:.1f} KB)")
        
        # Output filename
        output_filename = st.text_input(
            "Output Filename",
            value="commodity_prices.csv",
            help="Name of the output CSV file"
        )
        
        if st.button("Process PDFs", type="primary"):
            _process_uploaded_files(uploaded_files, output_filename)


def _handle_folder_selection():
    """Handle local folder selection processing."""
    folder_path = st.text_input(
        "Enter Folder Path",
        value=str(Path("input_pdfs").absolute()),
        help="Full path to the folder containing PDF files"
    )
    
    folder = Path(folder_path)
    
    if folder.exists():
        pdf_files = list(folder.glob("*.pdf"))
        if pdf_files:
            st.success(f"**{len(pdf_files)} PDF file(s) found**")
            
            with st.expander("PDF Files in Folder", expanded=False):
                for f in sorted(pdf_files)[:20]:  # Show first 20
                    st.text(f"- {f.name}")
                if len(pdf_files) > 20:
                    st.text(f"... and {len(pdf_files) - 20} more")
        else:
            st.warning("No PDF files found in the specified folder.")
    else:
        st.error("Folder does not exist. Please enter a valid path.")
    
    # Output filename
    output_filename = st.text_input(
        "Output Filename",
        value="commodity_prices.csv",
        help="Name of the output CSV file"
    )
    
    if st.button("Process Folder", type="primary"):
        if folder.exists():
            _process_folder(folder, output_filename)
        else:
            st.error("Please enter a valid folder path.")


def _process_uploaded_files(uploaded_files, output_filename: str):
    """Process uploaded PDF files."""
    # Prepare files
    files_data = [(f.name, f.read()) for f in uploaded_files]
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def progress_callback(current: int, total: int, message: str):
        progress = current / total
        progress_bar.progress(progress)
        status_text.text(message)
    
    # Process files
    wrapper = ETLWrapper(output_dir=OUTPUT_DIR)
    result = wrapper.process_uploaded_files(
        files_data,
        output_filename,
        progress_callback
    )
    
    # Update session state
    _handle_etl_result(result)
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")


def _process_folder(folder: Path, output_filename: str):
    """Process PDF files from a folder."""
    pdf_files = sorted(folder.glob("*.pdf"))
    
    if not pdf_files:
        st.error("No PDF files found in the folder.")
        return
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def progress_callback(current: int, total: int, message: str):
        progress = current / total
        progress_bar.progress(progress)
        status_text.text(message)
    
    # Process files
    wrapper = ETLWrapper(output_dir=OUTPUT_DIR)
    result = wrapper.process_pdfs(
        pdf_files,
        output_filename,
        progress_callback
    )
    
    # Update session state
    _handle_etl_result(result)
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")


def _handle_etl_result(result: ETLResult):
    """Handle ETL processing result."""
    if result.success:
        st.session_state.processed_df = result.dataframe
        st.session_state.csv_path = result.csv_path
        st.session_state.processing_complete = True
        st.session_state.log_messages = result.log_messages
    else:
        st.error(f"Processing failed: {result.error_message}")
        st.session_state.processing_complete = False


# =============================================================================
# Page: Data Preview
# =============================================================================

def page_data_preview():
    """Render the Data Preview page."""
    st.title("Data Preview")
    st.markdown("---")
    
    # Try to load data
    df = st.session_state.processed_df
    if df is None:
        df = load_existing_csv()
    
    if df is None or df.empty:
        st.warning("No data available. Please process PDF files first.")
        return
    
    # Filters
    st.subheader("Filters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        categories = ['All'] + sorted(df['category'].unique().tolist())
        selected_category = st.selectbox("Category", categories)
    
    with col2:
        if selected_category != 'All':
            commodities = ['All'] + sorted(
                df[df['category'] == selected_category]['commodity'].unique().tolist()
            )
        else:
            commodities = ['All'] + sorted(df['commodity'].unique().tolist())
        selected_commodity = st.selectbox("Commodity", commodities)
    
    with col3:
        min_date = df['date'].min().date()
        max_date = df['date'].max().date()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
    
    # Apply filters
    filtered_df = df.copy()
    
    if selected_category != 'All':
        filtered_df = filtered_df[filtered_df['category'] == selected_category]
    
    if selected_commodity != 'All':
        filtered_df = filtered_df[filtered_df['commodity'] == selected_commodity]
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (filtered_df['date'].dt.date >= start_date) &
            (filtered_df['date'].dt.date <= end_date)
        ]
    
    # Display stats
    st.markdown("---")
    st.subheader("Data Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Filtered Records", f"{len(filtered_df):,}")
    with col2:
        st.metric("Total Records", f"{len(df):,}")
    with col3:
        if 'price' in filtered_df.columns and not filtered_df.empty:
            avg_price = filtered_df['price'].mean()
            st.metric("Avg Price", f"₱{avg_price:.2f}")
    with col4:
        if 'price' in filtered_df.columns and not filtered_df.empty:
            price_range = f"₱{filtered_df['price'].min():.2f} - ₱{filtered_df['price'].max():.2f}"
            st.metric("Price Range", price_range)
    
    # Data table
    st.markdown("---")
    st.subheader("Data Table")
    
    # Format for display
    display_df = filtered_df.copy()
    if 'date' in display_df.columns:
        display_df['date'] = display_df['date'].dt.strftime('%Y-%m-%d')
    if 'price' in display_df.columns:
        display_df['price'] = display_df['price'].apply(lambda x: f"₱{x:.2f}" if pd.notna(x) else "N/A")
    
    st.dataframe(
        display_df,
        use_container_width=True,
        height=500
    )
    
    # Download filtered data
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        csv_data = get_csv_download_data(filtered_df)
        st.download_button(
            label="Download Filtered Data (CSV)",
            data=csv_data,
            file_name="filtered_commodity_prices.csv",
            mime="text/csv"
        )
    
    with col2:
        full_csv = get_csv_download_data(df)
        st.download_button(
            label="Download Full Dataset (CSV)",
            data=full_csv,
            file_name="commodity_prices.csv",
            mime="text/csv"
        )


# =============================================================================
# Page: Time-Series Visualization
# =============================================================================

def page_visualization():
    """Render the Time-Series Visualization page."""
    st.title("Time-Series Visualization")
    st.markdown("---")
    
    # Load data
    df = st.session_state.processed_df
    if df is None:
        df = load_existing_csv()
    
    if df is None or df.empty:
        st.warning("No data available. Please process PDF files first.")
        return
    
    # Sidebar-like filters in columns
    st.subheader("Chart Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Category selection
        categories = sorted(df['category'].unique().tolist())
        selected_categories = st.multiselect(
            "Select Categories",
            categories,
            default=categories[:2] if len(categories) >= 2 else categories
        )
    
    with col2:
        # Commodity selection based on categories
        if selected_categories:
            available_commodities = df[
                df['category'].isin(selected_categories)
            ]['commodity'].unique().tolist()
        else:
            available_commodities = df['commodity'].unique().tolist()
        
        available_commodities = sorted(available_commodities)
        selected_commodities = st.multiselect(
            "Select Commodities",
            available_commodities,
            default=available_commodities[:5] if len(available_commodities) >= 5 else available_commodities
        )
    
    # Date range
    col1, col2 = st.columns(2)
    
    with col1:
        min_date = df['date'].min().date()
        max_date = df['date'].max().date()
        start_date = st.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )
    
    with col2:
        end_date = st.date_input(
            "End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )
    
    # Chart options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        chart_type = st.selectbox(
            "Chart Type",
            ["Line Chart", "Area Chart", "Bar Chart"]
        )
    
    with col2:
        show_markers = st.checkbox("Show Markers", value=True)
    
    with col3:
        show_range_slider = st.checkbox("Show Range Slider", value=True)
    
    # Filter data
    if not selected_commodities:
        st.info("Please select at least one commodity to display.")
        return
    
    filtered_df = df[
        (df['commodity'].isin(selected_commodities)) &
        (df['date'].dt.date >= start_date) &
        (df['date'].dt.date <= end_date)
    ].copy()
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters.")
        return
    
    # Create chart
    st.markdown("---")
    st.subheader("Price Trends")
    
    # Pivot for better visualization
    chart_data = filtered_df.pivot_table(
        index='date',
        columns='commodity',
        values='price',
        aggfunc='mean'
    ).reset_index()
    
    # Create Plotly figure
    fig = go.Figure()
    
    for commodity in selected_commodities:
        if commodity in chart_data.columns:
            commodity_data = chart_data[['date', commodity]].dropna()
            
            if chart_type == "Line Chart":
                fig.add_trace(go.Scatter(
                    x=commodity_data['date'],
                    y=commodity_data[commodity],
                    mode='lines+markers' if show_markers else 'lines',
                    name=commodity,
                    hovertemplate=f"<b>{commodity}</b><br>" +
                                  "Date: %{x|%Y-%m-%d}<br>" +
                                  "Price: ₱%{y:.2f}<extra></extra>"
                ))
            elif chart_type == "Area Chart":
                fig.add_trace(go.Scatter(
                    x=commodity_data['date'],
                    y=commodity_data[commodity],
                    mode='lines+markers' if show_markers else 'lines',
                    fill='tozeroy',
                    name=commodity,
                    hovertemplate=f"<b>{commodity}</b><br>" +
                                  "Date: %{x|%Y-%m-%d}<br>" +
                                  "Price: ₱%{y:.2f}<extra></extra>"
                ))
            else:  # Bar Chart
                fig.add_trace(go.Bar(
                    x=commodity_data['date'],
                    y=commodity_data[commodity],
                    name=commodity,
                    hovertemplate=f"<b>{commodity}</b><br>" +
                                  "Date: %{x|%Y-%m-%d}<br>" +
                                  "Price: ₱%{y:.2f}<extra></extra>"
                ))
    
    # Update layout
    fig.update_layout(
        title="Commodity Price Trends Over Time",
        xaxis_title="Date",
        yaxis_title="Price (₱)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        height=600
    )
    
    if show_range_slider:
        fig.update_xaxes(rangeslider_visible=True)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Statistics table
    st.markdown("---")
    st.subheader("Price Statistics")
    
    stats_df = filtered_df.groupby('commodity').agg({
        'price': ['mean', 'min', 'max', 'std', 'count']
    }).round(2)
    stats_df.columns = ['Average', 'Min', 'Max', 'Std Dev', 'Data Points']
    stats_df = stats_df.reset_index()
    stats_df.columns = ['Commodity', 'Average (₱)', 'Min (₱)', 'Max (₱)', 'Std Dev', 'Data Points']
    
    st.dataframe(stats_df, use_container_width=True)
    
    # Price comparison chart
    st.markdown("---")
    st.subheader("Price Comparison")
    
    comparison_fig = px.box(
        filtered_df,
        x='commodity',
        y='price',
        color='category',
        title="Price Distribution by Commodity"
    )
    comparison_fig.update_layout(
        xaxis_title="Commodity",
        yaxis_title="Price (₱)",
        height=500
    )
    comparison_fig.update_xaxes(tickangle=45)
    
    st.plotly_chart(comparison_fig, use_container_width=True)


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""
    # Sidebar navigation
    st.sidebar.title("Navigation")
    st.sidebar.markdown("---")
    
    pages = {
        "Home": page_home,
        "Batch PDF Processing": page_batch_processing,
        "Data Preview": page_data_preview,
        "Time-Series Visualization": page_visualization
    }
    
    # Page selection
    selected_page = st.sidebar.radio(
        "Go to",
        list(pages.keys()),
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    # Quick info in sidebar
    st.sidebar.subheader("Quick Info")
    df = load_existing_csv()
    if df is not None and not df.empty:
        st.sidebar.metric("Total Records", f"{len(df):,}")
        st.sidebar.metric("Categories", f"{df['category'].nunique()}")
        st.sidebar.metric("Commodities", f"{df['commodity'].nunique()}")
    else:
        st.sidebar.info("No data loaded")
    
    st.sidebar.markdown("---")
    st.sidebar.caption("Commodity Price ETL Pipeline v1.0")
    
    # Render selected page
    pages[selected_page]()


if __name__ == "__main__":
    main()

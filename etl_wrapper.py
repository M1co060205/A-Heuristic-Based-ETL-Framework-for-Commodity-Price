"""
ETL Wrapper Module for Streamlit Integration

This module provides a modular interface to the commodity_price_etl pipeline,
making it easy to swap out the ETL function if needed.
"""

import io
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Callable
from dataclasses import dataclass

import pandas as pd

# Import the ETL components from the main module
from commodity_price_etl import (
    CommodityPriceETL,
    PDFProcessor,
    PriceRecord,
    Config
)


@dataclass
class ETLResult:
    """Result container for ETL processing."""
    success: bool
    records_count: int
    dataframe: Optional[pd.DataFrame]
    csv_path: Optional[Path]
    log_messages: List[str]
    error_message: Optional[str] = None


class StreamlitLogHandler(logging.Handler):
    """Custom log handler that captures log messages for Streamlit display."""
    
    def __init__(self):
        super().__init__()
        self.messages: List[str] = []
    
    def emit(self, record):
        msg = self.format(record)
        self.messages.append(msg)
    
    def clear(self):
        self.messages = []


class ETLWrapper:
    """
    Wrapper class for the Commodity Price ETL pipeline.
    
    This class provides a clean interface for Streamlit integration and
    can be easily modified to use a different ETL implementation.
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize the ETL wrapper.
        
        Args:
            output_dir: Custom output directory. Defaults to Config.OUTPUT_DIR.
        """
        self.output_dir = output_dir or Config.OUTPUT_DIR
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup custom log handler
        self.log_handler = StreamlitLogHandler()
        self.log_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
    
    def process_pdfs(
        self,
        pdf_files: List[Path],
        output_filename: str = "commodity_prices.csv",
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> ETLResult:
        """
        Process a list of PDF files and extract commodity price data.
        
        Args:
            pdf_files: List of PDF file paths to process.
            output_filename: Name of the output CSV file.
            progress_callback: Optional callback for progress updates.
                              Signature: (current, total, message) -> None
        
        Returns:
            ETLResult containing the processing results.
        """
        self.log_handler.clear()
        
        if not pdf_files:
            return ETLResult(
                success=False,
                records_count=0,
                dataframe=None,
                csv_path=None,
                log_messages=[],
                error_message="No PDF files provided."
            )
        
        try:
            # Create a custom config with our output settings
            config = Config()
            config.OUTPUT_DIR = self.output_dir
            config.OUTPUT_FILE = output_filename
            
            # Initialize ETL pipeline
            etl = CommodityPriceETL(config)
            
            # Add our custom log handler
            etl.logger.addHandler(self.log_handler)
            
            # Process each PDF
            all_records: List[PriceRecord] = []
            
            for idx, pdf_path in enumerate(pdf_files):
                if progress_callback:
                    progress_callback(idx + 1, len(pdf_files), f"Processing: {pdf_path.name}")
                
                records = etl.processor.process_pdf(pdf_path)
                all_records.extend(records)
            
            # Store records in ETL instance for deduplication and cleaning
            etl.all_records = all_records
            
            # Deduplicate and sort
            etl._deduplicate_records()
            etl._sort_records()
            
            # Clean data
            etl._clean_price_data()
            
            # Save to CSV
            etl._save_to_csv()
            
            # Convert to DataFrame
            df = self._records_to_dataframe(etl.all_records)
            
            csv_path = self.output_dir / output_filename
            
            return ETLResult(
                success=True,
                records_count=len(etl.all_records),
                dataframe=df,
                csv_path=csv_path,
                log_messages=self.log_handler.messages.copy()
            )
            
        except Exception as e:
            return ETLResult(
                success=False,
                records_count=0,
                dataframe=None,
                csv_path=None,
                log_messages=self.log_handler.messages.copy(),
                error_message=str(e)
            )
    
    def process_uploaded_files(
        self,
        uploaded_files: List[Tuple[str, bytes]],
        output_filename: str = "commodity_prices.csv",
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> ETLResult:
        """
        Process uploaded PDF files (from Streamlit file uploader).
        
        Args:
            uploaded_files: List of tuples (filename, file_bytes).
            output_filename: Name of the output CSV file.
            progress_callback: Optional callback for progress updates.
        
        Returns:
            ETLResult containing the processing results.
        """
        import tempfile
        import os
        
        temp_dir = Path(tempfile.mkdtemp())
        temp_files: List[Path] = []
        
        try:
            # Save uploaded files to temp directory
            for filename, file_bytes in uploaded_files:
                temp_path = temp_dir / filename
                temp_path.write_bytes(file_bytes)
                temp_files.append(temp_path)
            
            # Process the temp files
            result = self.process_pdfs(temp_files, output_filename, progress_callback)
            
            return result
            
        finally:
            # Cleanup temp files
            for temp_file in temp_files:
                try:
                    temp_file.unlink()
                except Exception:
                    pass
            try:
                temp_dir.rmdir()
            except Exception:
                pass
    
    def process_folder(
        self,
        folder_path: Path,
        output_filename: str = "commodity_prices.csv",
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> ETLResult:
        """
        Process all PDF files in a folder.
        
        Args:
            folder_path: Path to the folder containing PDF files.
            output_filename: Name of the output CSV file.
            progress_callback: Optional callback for progress updates.
        
        Returns:
            ETLResult containing the processing results.
        """
        if not folder_path.exists():
            return ETLResult(
                success=False,
                records_count=0,
                dataframe=None,
                csv_path=None,
                log_messages=[],
                error_message=f"Folder not found: {folder_path}"
            )
        
        pdf_files = sorted(folder_path.glob("*.pdf"))
        
        if not pdf_files:
            return ETLResult(
                success=False,
                records_count=0,
                dataframe=None,
                csv_path=None,
                log_messages=[],
                error_message=f"No PDF files found in: {folder_path}"
            )
        
        return self.process_pdfs(pdf_files, output_filename, progress_callback)
    
    def _records_to_dataframe(self, records: List[PriceRecord]) -> pd.DataFrame:
        """Convert PriceRecord list to pandas DataFrame."""
        if not records:
            return pd.DataFrame(columns=['date', 'category', 'commodity', 'specification', 'price', 'source_file'])
        
        data = [
            {
                'date': record.date.strftime('%Y-%m-%d'),
                'category': record.category,
                'commodity': record.commodity,
                'specification': record.specification,
                'price': record.price,
                'source_file': record.source_file
            }
            for record in records
        ]
        
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        return df
    
    @staticmethod
    def load_csv(csv_path: Path) -> Optional[pd.DataFrame]:
        """
        Load a CSV file into a DataFrame.
        
        Args:
            csv_path: Path to the CSV file.
        
        Returns:
            DataFrame or None if file doesn't exist.
        """
        if not csv_path.exists():
            return None
        
        df = pd.read_csv(csv_path)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        return df


# Default ETL function that can be swapped out
def run_etl_pipeline(
    pdf_files: List[Path],
    output_dir: Path,
    output_filename: str = "commodity_prices.csv",
    progress_callback: Optional[Callable[[int, int, str], None]] = None
) -> ETLResult:
    """
    Main ETL function that can be easily replaced with a different implementation.
    
    This is the primary entry point for the Streamlit app. To use a different
    ETL implementation, simply replace this function.
    
    Args:
        pdf_files: List of PDF file paths to process.
        output_dir: Directory to save the output CSV.
        output_filename: Name of the output CSV file.
        progress_callback: Optional callback for progress updates.
    
    Returns:
        ETLResult containing the processing results.
    """
    wrapper = ETLWrapper(output_dir=output_dir)
    return wrapper.process_pdfs(pdf_files, output_filename, progress_callback)

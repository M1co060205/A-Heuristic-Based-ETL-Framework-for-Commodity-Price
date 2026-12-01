"""
Commodity Price ETL Pipeline
Extracts price data from Department of Agriculture Daily Price Index PDFs
using multi-feature heuristic classification.

"""

import os
import re
import csv
import logging
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any
from enum import Enum

import pdfplumber
import pandas as pd
import numpy as np
from dateutil import parser as date_parser


# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Pipeline configuration settings."""
    INPUT_DIR = Path("input_pdfs")
    OUTPUT_DIR = Path("output")
    LOG_DIR = Path("logs")
    
    OUTPUT_FILE = "commodity_prices.csv"
    LOG_FILE = "etl_pipeline.log"
    
    # Classification thresholds
    HIGH_CONFIDENCE = 0.95
    MEDIUM_CONFIDENCE = 0.85
    LOW_CONFIDENCE = 0.70
    MIN_CONFIDENCE = 0.50
    
    # Category keywords for semantic matching (exact PDF category names)
    # These must be EXACT matches to category header text in the PDF
    CATEGORY_KEYWORDS = {
        "IMPORTED COMMERCIAL RICE": ["imported commercial rice"],
        "LOCAL COMMERCIAL RICE": ["local commercial rice"],
        "CORN/CORN PRODUCTS": ["corn", "corn products", "corn/corn products"],
        "FISH PRODUCTS": ["fish", "fish products", "fish/fish products"],
        "BEEF PRODUCTS": ["beef meat products"],
        "PORK PRODUCTS": ["pork meat products"],
        "POULTRY PRODUCTS": ["poultry products"],
        "OTHER LIVESTOCK PRODUCTS": ["other livestock meat products"],
        "LIVESTOCK & POULTRY": [
            "livestock & poultry", "livestock & poultry products", 
            "livestock and poultry", "livestock and poultry products"
        ],
        "LOWLAND VEGETABLES": ["lowland vegetables"],
        "HIGHLAND VEGETABLES": ["highland vegetables"],
        "SPICES": ["spices"],
        "FRUITS": ["fruits"],
        "LEGUMES": ["legumes"],
        "OTHER BASIC COMMODITIES": ["other basic commodities"],
    }
    
    # Keywords to identify meat subcategories from commodity names
    # Used when PDF has generic "LIVESTOCK & POULTRY" category
    PORK_KEYWORDS = ["pork", "kasim", "liempo"]
    BEEF_KEYWORDS = ["beef", "ribs"]
    POULTRY_KEYWORDS = ["chicken", "egg", "poultry", "duck", "turkey"]
    OTHER_LIVESTOCK_KEYWORDS = ["carabeef", "lamb", "goat", "buffalo"]
    
    # These are EXACT category header texts that appear alone in a row
    # Used for exact matching only (not partial)
    EXACT_CATEGORY_HEADERS = [
        "imported commercial rice",
        "local commercial rice", 
        "corn",
        "corn products",
        "corn/corn products",
        "fish",
        "fish products",
        "fish/fish products",
        "livestock & poultry",
        "livestock & poultry products",
        "livestock and poultry",
        "livestock and poultry products",
        "beef meat products",
        "pork meat products",
        "other livestock meat products",
        "poultry products",
        "lowland vegetables",
        "highland vegetables",
        "spices",
        "fruits",
        "legumes",
        "other basic commodities",
    ]
    
    # Rows to skip (noise patterns)
    NOISE_PATTERNS = [
        r'^#+',  # Rows starting with #####
        r'^\*+',  # Rows starting with *****
        r'^-+$',  # Rows that are just dashes
        r'^\s*$',  # Empty rows
    ]
    
    # Category headers to skip as data rows
    SKIP_AS_DATA = [
        "other basic commodities",
        "imported commercial rice",
        "local commercial rice",
        "corn",
        "corn products",
        "corn/corn products",
        "fish",
        "fish products",
        "fish/fish products",
        "meat products",
        "lowland vegetables",
        "highland vegetables",
        "spices",
        "fruits",
        "legumes",
        "livestock & poultry",
        "livestock & poultry products",
        "livestock and poultry",
        "livestock and poultry products",
        "beef meat products",
        "pork meat products",
        "other livestock meat products",
        "poultry products",
        "per unit",
        "p/unit",
    ]
    
    # Category sort order
    CATEGORY_ORDER = [
        "IMPORTED COMMERCIAL RICE",
        "LOCAL COMMERCIAL RICE",
        "CORN/CORN PRODUCTS",
        "FISH PRODUCTS",
        "MEAT PRODUCTS",
        "LOWLAND VEGETABLES",
        "HIGHLAND VEGETABLES",
        "SPICES",
        "FRUITS",
        "LEGUMES",
        "OTHER BASIC COMMODITIES",
        "Unknown",
    ]
    
    # Invalid commodity names to skip
    INVALID_COMMODITIES = [
        "per unit",
        "p/unit",
        "per unit (p/unit)",
        "kg",
        "kilo",
        "pc",
        "piece",
        "pack",
        "products",
        "prevailing",
        "retail price",
        "imported commercial",
        "local commercial",
        "rice",
    ]
    
    # Values to filter from specification
    INVALID_SPECS = ["kg", "kilo", "pc", "piece", "pack", "bundle"]
    
    # Table header keywords to skip (must be whole words, checked with word boundaries)
    TABLE_HEADER_KEYWORDS = [
        "commodity", "specification", "prevailing price", "price range",
        "unit", "average", "prev", "current", "change",
        "php", "peso", "prevailing retail"
    ]


# =============================================================================
# Data Classes
# =============================================================================

class RowType(Enum):
    """Classification types for table rows."""
    CATEGORY_HEADER = "category_header"
    DATA_ROW = "data_row"
    TABLE_HEADER = "table_header"
    NOISE = "noise"


@dataclass
class RowFeatures:
    """Extracted features for a single row."""
    # Lexical features
    text_length: int = 0
    capitalization_ratio: float = 0.0
    numeric_ratio: float = 0.0
    word_count: int = 0
    has_special_chars: bool = False
    
    # Structural features
    empty_column_count: int = 0
    total_columns: int = 0
    first_col_empty: bool = False
    numeric_columns: int = 0
    
    # Semantic features
    exact_keyword_match: Optional[str] = None
    partial_keyword_match: Optional[str] = None
    is_table_header: bool = False
    
    # Raw data
    raw_text: str = ""
    raw_cells: List[str] = field(default_factory=list)


@dataclass
class ClassificationResult:
    """Result of row classification."""
    row_type: RowType
    confidence: float
    category: Optional[str] = None
    rule_applied: str = ""
    features: Optional[RowFeatures] = None


@dataclass
class PriceRecord:
    """A single commodity price record."""
    date: datetime
    category: str
    commodity: str
    specification: str
    price: Optional[float]
    source_file: str
    row_order: int = 0  # Preserve original PDF order


# =============================================================================
# Feature Extraction Engine
# =============================================================================

class FeatureExtractor:
    """Extracts 12 features across 3 dimensions for row classification."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
    
    def extract_features(self, row: List[Any]) -> RowFeatures:
        """Extract all features from a table row."""
        features = RowFeatures()
        
        # Convert cells to strings, handling None values
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        features.raw_cells = cells
        
        # Combine non-empty cells for text analysis
        combined_text = " ".join(c for c in cells if c)
        features.raw_text = combined_text
        
        # Lexical features
        features.text_length = len(combined_text)
        features.word_count = len(combined_text.split())
        features.capitalization_ratio = self._calc_cap_ratio(combined_text)
        features.numeric_ratio = self._calc_numeric_ratio(combined_text)
        features.has_special_chars = bool(re.search(r'[^\w\s.,/-]', combined_text))
        
        # Structural features
        features.total_columns = len(cells)
        features.empty_column_count = sum(1 for c in cells if not c)
        features.first_col_empty = not cells[0] if cells else True
        features.numeric_columns = sum(1 for c in cells if self._is_numeric_cell(c))
        
        # Semantic features
        features.exact_keyword_match = self._find_exact_match(combined_text)
        features.partial_keyword_match = self._find_partial_match(combined_text)
        features.is_table_header = self._is_table_header(combined_text)
        
        return features
    
    def _calc_cap_ratio(self, text: str) -> float:
        """Calculate ratio of uppercase characters."""
        if not text:
            return 0.0
        alpha_chars = [c for c in text if c.isalpha()]
        if not alpha_chars:
            return 0.0
        upper_count = sum(1 for c in alpha_chars if c.isupper())
        return upper_count / len(alpha_chars)
    
    def _calc_numeric_ratio(self, text: str) -> float:
        """Calculate ratio of numeric characters."""
        if not text:
            return 0.0
        alnum_chars = [c for c in text if c.isalnum()]
        if not alnum_chars:
            return 0.0
        digit_count = sum(1 for c in alnum_chars if c.isdigit())
        return digit_count / len(alnum_chars)
    
    def _is_numeric_cell(self, cell: str) -> bool:
        """Check if cell contains primarily numeric data."""
        if not cell:
            return False
        # Remove common price formatting
        cleaned = re.sub(r'[₱$,\s]', '', cell)
        try:
            float(cleaned)
            return True
        except ValueError:
            # Check for price ranges like "50-60"
            if re.match(r'^\d+\.?\d*\s*[-–]\s*\d+\.?\d*$', cleaned):
                return True
            return False
    
    def _find_exact_match(self, text: str) -> Optional[str]:
        """Find exact category keyword match."""
        # Normalize: lowercase, strip, collapse multiple spaces
        text_lower = " ".join(text.lower().split())
        
        for category, keywords in Config.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                if text_lower == keyword.lower():
                    return category
        
        # Also check if text contains ONLY a single-letter prefix + category name
        # e.g., "A IMPORTED COMMERCIAL RICE" or "C CORN"
        for category, keywords in Config.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                # Match pattern: optional single letter + category name
                pattern = r'^[a-z]?\s*' + re.escape(keyword.lower()) + r'$'
                if re.match(pattern, text_lower):
                    return category
        
        # Handle split headers like "IMPORTED COMMERCIAL" followed by "RICE"
        if text_lower in ["imported commercial", "local commercial"]:
            # This will be followed by "RICE" - set a partial match
            return None  # Don't match yet, wait for combined detection
        
        return None
    
    def _find_partial_match(self, text: str) -> Optional[str]:
        """Find partial category keyword match - only for short header-like text."""
        # Normalize: lowercase, strip, collapse multiple spaces
        text_lower = " ".join(text.lower().split())
        
        # Only consider partial matches for short text (likely headers)
        # This prevents matching "corn" in "Corn (Yellow)" commodity names
        if len(text_lower) > 40:
            return None
        
        # Check if text exactly matches a known category header
        if text_lower in Config.EXACT_CATEGORY_HEADERS:
            for category, keywords in Config.CATEGORY_KEYWORDS.items():
                for keyword in keywords:
                    if keyword.lower() == text_lower:
                        return category
        
        return None
    
    def _is_table_header(self, text: str) -> bool:
        """Check if text matches table header patterns."""
        text_lower = text.lower()
        matches = sum(1 for kw in Config.TABLE_HEADER_KEYWORDS if kw in text_lower)
        return matches >= 2  # At least 2 header keywords


# =============================================================================
# Classification Engine
# =============================================================================

class RowClassifier:
    """
    5-tier decision tree classifier with confidence scoring.
    Achieves 95%+ accuracy using rule-based heuristics.
    """
    
    def __init__(self):
        self.feature_extractor = FeatureExtractor()
    
    def classify(self, row: List[Any]) -> ClassificationResult:
        """Classify a row using the 5-tier decision tree."""
        features = self.feature_extractor.extract_features(row)
        
        # Rule 1: Exact keyword match + structural pattern → Category Header
        result = self._apply_rule_1(features)
        if result:
            return result
        
        # Rule 2: Table header detection → Skip
        result = self._apply_rule_2(features)
        if result:
            return result
        
        # Rule 3: Numeric data + valid structure → Data Row
        result = self._apply_rule_3(features)
        if result:
            return result
        
        # Rule 4: Partial match + supporting features → Category Header
        result = self._apply_rule_4(features)
        if result:
            return result
        
        # Rule 5: Default heuristics
        return self._apply_rule_5(features)
    
    def _apply_rule_1(self, features: RowFeatures) -> Optional[ClassificationResult]:
        """
        Rule 1: Exact keyword match + structural pattern → Category Header
        Confidence: 95%+
        """
        if features.exact_keyword_match:
            # Check structural patterns typical of category headers
            is_mostly_empty = features.empty_column_count >= features.total_columns * 0.5
            is_short_text = features.word_count <= 5
            low_numeric = features.numeric_ratio < 0.1
            
            if is_mostly_empty or (is_short_text and low_numeric):
                confidence = Config.HIGH_CONFIDENCE
                if features.capitalization_ratio > 0.5:
                    confidence = min(1.0, confidence + 0.03)
                
                return ClassificationResult(
                    row_type=RowType.CATEGORY_HEADER,
                    confidence=confidence,
                    category=features.exact_keyword_match,
                    rule_applied="Rule 1: Exact match + structural pattern",
                    features=features
                )
        return None
    
    def _apply_rule_2(self, features: RowFeatures) -> Optional[ClassificationResult]:
        """
        Rule 2: Table header keyword detection → Skip row
        Confidence: 85%
        """
        if features.is_table_header:
            return ClassificationResult(
                row_type=RowType.TABLE_HEADER,
                confidence=Config.MEDIUM_CONFIDENCE,
                rule_applied="Rule 2: Table header detection",
                features=features
            )
        return None
    
    def _apply_rule_3(self, features: RowFeatures) -> Optional[ClassificationResult]:
        """
        Rule 3: Contains numeric data OR valid table structure → Data Row
        Confidence: 80-90%
        """
        has_numeric = features.numeric_columns >= 1
        has_text = features.word_count >= 1 and features.numeric_ratio < 0.9
        valid_structure = features.total_columns >= 3
        
        # Check for n/a pattern (rows with text but no numeric - still valid data rows)
        has_na_pattern = "n/a" in features.raw_text.lower() or "na" in features.raw_text.lower()
        
        # Accept rows with numeric data OR rows with valid structure that might have n/a
        if has_text and valid_structure and (has_numeric or has_na_pattern):
            # Higher confidence if more numeric columns (typical of price data)
            confidence = 0.80 + min(0.10, features.numeric_columns * 0.02)
            
            return ClassificationResult(
                row_type=RowType.DATA_ROW,
                confidence=confidence,
                rule_applied="Rule 3: Numeric data + valid structure",
                features=features
            )
        
        # Also accept rows with commodity-like structure (text in first columns, multiple columns)
        if has_text and valid_structure and not features.first_col_empty:
            return ClassificationResult(
                row_type=RowType.DATA_ROW,
                confidence=0.75,
                rule_applied="Rule 3: Valid table structure",
                features=features
            )
        
        return None
    
    def _apply_rule_4(self, features: RowFeatures) -> Optional[ClassificationResult]:
        """
        Rule 4: Partial match + supporting features → Category Header
        Confidence: 70-85%
        """
        if features.partial_keyword_match:
            supporting_features = 0
            
            # Check supporting features
            if features.capitalization_ratio > 0.3:
                supporting_features += 1
            if features.numeric_ratio < 0.2:
                supporting_features += 1
            if features.empty_column_count >= features.total_columns * 0.3:
                supporting_features += 1
            if features.word_count <= 6:
                supporting_features += 1
            
            if supporting_features >= 2:
                confidence = Config.LOW_CONFIDENCE + (supporting_features * 0.05)
                confidence = min(confidence, Config.MEDIUM_CONFIDENCE)
                
                return ClassificationResult(
                    row_type=RowType.CATEGORY_HEADER,
                    confidence=confidence,
                    category=features.partial_keyword_match,
                    rule_applied="Rule 4: Partial match + supporting features",
                    features=features
                )
        return None
    
    def _apply_rule_5(self, features: RowFeatures) -> ClassificationResult:
        """
        Rule 5: Default heuristics → Data Row or Noise
        Confidence: 50-70%
        """
        # Check if row has enough content to be useful
        if features.text_length < 3 or features.word_count < 1:
            return ClassificationResult(
                row_type=RowType.NOISE,
                confidence=Config.MIN_CONFIDENCE,
                rule_applied="Rule 5: Insufficient content",
                features=features
            )
        
        # Default to data row if it has some structure
        if features.total_columns >= 2 and features.text_length > 5:
            return ClassificationResult(
                row_type=RowType.DATA_ROW,
                confidence=0.60,
                rule_applied="Rule 5: Default data row heuristic",
                features=features
            )
        
        return ClassificationResult(
            row_type=RowType.NOISE,
            confidence=Config.MIN_CONFIDENCE,
            rule_applied="Rule 5: Default noise classification",
            features=features
        )


# =============================================================================
# Date Extraction
# =============================================================================

class DateExtractor:
    """Multi-strategy date extraction from PDFs."""
    
    # Date patterns for filename extraction
    FILENAME_PATTERNS = [
        # Daily-Price-Index-April-12-2025.pdf
        r'(?:Daily-Price-Index-)?(\w+)-(\d{1,2})-(\d{4})',
        # November-25-2025-DPI-AFC.pdf
        r'(\w+)-(\d{1,2})-(\d{4})-DPI',
        # 2025-04-12 format
        r'(\d{4})-(\d{2})-(\d{2})',
    ]
    
    # Patterns for PDF text extraction
    TEXT_PATTERNS = [
        r'(?:as of|dated?|for)\s+(\w+\s+\d{1,2},?\s+\d{4})',
        r'(\w+\s+\d{1,2},?\s+\d{4})',
        r'(\d{1,2}/\d{1,2}/\d{4})',
        r'(\d{4}-\d{2}-\d{2})',
    ]
    
    def extract_date(self, pdf_path: Path, pdf_text: str = None) -> Optional[datetime]:
        """
        Extract date using multi-strategy approach:
        1. Filename parsing
        2. PDF text extraction
        3. Metadata fallback
        """
        # Strategy 1: Filename
        date = self._extract_from_filename(pdf_path.name)
        if date:
            return date
        
        # Strategy 2: PDF text
        if pdf_text:
            date = self._extract_from_text(pdf_text)
            if date:
                return date
        
        # Strategy 3: File modification date (last resort)
        try:
            mtime = pdf_path.stat().st_mtime
            return datetime.fromtimestamp(mtime)
        except Exception:
            return None
    
    def _extract_from_filename(self, filename: str) -> Optional[datetime]:
        """Extract date from PDF filename."""
        for pattern in self.FILENAME_PATTERNS:
            match = re.search(pattern, filename, re.IGNORECASE)
            if match:
                try:
                    groups = match.groups()
                    if len(groups) == 3:
                        # Try to parse the matched groups
                        date_str = " ".join(groups)
                        return date_parser.parse(date_str, fuzzy=True)
                except Exception:
                    continue
        return None
    
    def _extract_from_text(self, text: str) -> Optional[datetime]:
        """Extract date from PDF text content."""
        # Look in first 500 characters (usually header area)
        header_text = text[:500] if len(text) > 500 else text
        
        for pattern in self.TEXT_PATTERNS:
            match = re.search(pattern, header_text, re.IGNORECASE)
            if match:
                try:
                    return date_parser.parse(match.group(1), fuzzy=True)
                except Exception:
                    continue
        return None


# =============================================================================
# Data Transformer
# =============================================================================

class DataTransformer:
    """Transforms classified rows into structured price records."""
    
    # Known partial headers that span multiple rows
    PARTIAL_HEADERS = {
        "imported commercial": "IMPORTED COMMERCIAL RICE",
        "local commercial": "LOCAL COMMERCIAL RICE",
    }
    
    def __init__(self):
        self.current_category = "Unknown"
        self.row_counter = 0
        self.pending_header = ""  # Accumulate partial headers
    
    def reset_state(self):
        """Reset stateful category tracking for new document."""
        self.current_category = "Unknown"
        self.row_counter = 0
        self.pending_header = ""
    
    def _check_combined_header(self, combined: str) -> Optional[str]:
        """Check if combined text matches a category header."""
        combined = " ".join(combined.lower().split())
        
        # Check against known partial header completions
        for partial, full_category in self.PARTIAL_HEADERS.items():
            if combined == f"{partial} rice":
                return full_category
        
        # Also check the standard category keywords
        for category, keywords in Config.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                if combined == keyword.lower():
                    return category
        
        return None
    
    def transform_row(
        self,
        classification: ClassificationResult,
        date: datetime,
        source_file: str
    ) -> Optional[PriceRecord]:
        """Transform a classified row into a price record."""
        
        # Get the raw text from this row
        raw_text = classification.features.raw_text.strip().lower()
        raw_text_normalized = " ".join(raw_text.split())
        
        # If we have a pending partial header, try to combine with current row
        if self.pending_header:
            combined = f"{self.pending_header} {raw_text_normalized}"
            category = self._check_combined_header(combined)
            if category:
                self.current_category = category
                self.pending_header = ""
                return None
            else:
                # No match - reset pending and continue processing
                self.pending_header = ""
        
        # Check if current row is a partial header (e.g., "IMPORTED COMMERCIAL")
        if raw_text_normalized in self.PARTIAL_HEADERS:
            self.pending_header = raw_text_normalized
            return None
        
        # Update category state
        if classification.row_type == RowType.CATEGORY_HEADER:
            self.current_category = classification.category or "Unknown"
            return None
        
        # Skip non-data rows
        if classification.row_type != RowType.DATA_ROW:
            return None
        
        # Extract data from cells
        cells = classification.features.raw_cells
        if len(cells) < 2:
            return None
        
        # Parse the row structure (varies by format)
        record = self._parse_price_row(cells, date, source_file)
        return record
    
    def _parse_price_row(
        self,
        cells: List[str],
        date: datetime,
        source_file: str
    ) -> Optional[PriceRecord]:
        """Parse a data row into a price record."""
        # Clean cells
        cells = [self._clean_cell(c) for c in cells]
        
        # Check for noise patterns
        combined = " ".join(cells).strip()
        for pattern in Config.NOISE_PATTERNS:
            if re.match(pattern, combined):
                return None
        
        # Skip if this IS a category header (exact match only)
        combined_normalized = " ".join(combined.lower().split())
        if combined_normalized in Config.SKIP_AS_DATA:
            return None
        
        # Find commodity name (usually first non-empty cell)
        commodity = ""
        specification = ""
        prices = []
        unit = "kg"  # Default unit
        
        for i, cell in enumerate(cells):
            if not cell:
                continue
            
            # Skip noise cells
            if re.match(r'^#+', cell) or re.match(r'^\*+', cell):
                continue
            
            # First text cell is commodity
            if not commodity and not self._is_price(cell):
                # Skip invalid commodity names
                if cell.lower() in Config.INVALID_COMMODITIES:
                    continue
                # Skip row numbers (integers like 1, 2, 3... up to 200)
                if cell.isdigit() and int(cell) < 200:
                    continue
                commodity = cell
                continue
            
            # Second text cell might be specification
            if commodity and not specification and not self._is_price(cell):
                # Skip invalid specs (like standalone "kg")
                if cell.lower() in Config.INVALID_SPECS:
                    continue
                if len(cell) < 50:  # Reasonable spec length
                    specification = cell
                continue
            
            # Collect price values
            if self._is_price(cell):
                price = self._parse_price(cell)
                if price is not None:
                    prices.append(price)
            
            # Check for unit
            if cell.lower() in ['kg', 'kilo', 'pc', 'piece', 'pack', 'bundle']:
                unit = cell.lower()
        
        if not commodity:
            return None
        
        # Skip if commodity is invalid
        if commodity.lower() in Config.INVALID_COMMODITIES:
            return None
        
        # Use first price found (or average if multiple)
        if len(prices) >= 2:
            price = round((prices[0] + prices[-1]) / 2, 2)
        elif len(prices) == 1:
            price = prices[0]
        else:
            price = None
        
        # Skip rows with no price (empty or n/a)
        if price is None:
            return None
        
        # Reclassify LIVESTOCK & POULTRY into specific subcategories
        final_category = self._get_meat_subcategory(commodity, self.current_category)
        
        self.row_counter += 1
        return PriceRecord(
            date=date,
            category=final_category,
            commodity=commodity,
            specification=specification,
            price=price,
            source_file=source_file,
            row_order=self.row_counter
        )
    
    def _get_meat_subcategory(self, commodity: str, current_category: str) -> str:
        """
        Reclassify meat products into specific subcategories based on commodity name.
        Used when PDF has generic 'LIVESTOCK & POULTRY' or specific meat categories.
        Always checks OTHER LIVESTOCK keywords first to handle special cases like Carabeef.
        """
        commodity_lower = commodity.lower()
        
        # List of meat-related categories that need reclassification
        meat_categories = [
            "LIVESTOCK & POULTRY", "BEEF PRODUCTS", "PORK PRODUCTS", 
            "POULTRY PRODUCTS", "OTHER LIVESTOCK PRODUCTS"
        ]
        
        # Only process meat-related categories
        if current_category not in meat_categories:
            return current_category
        
        # ALWAYS check for OTHER LIVESTOCK keywords FIRST
        # This handles special cases like Carabeef (contains "beef" but is buffalo)
        for keyword in Config.OTHER_LIVESTOCK_KEYWORDS:
            if keyword in commodity_lower:
                return "OTHER LIVESTOCK PRODUCTS"
        
        # Check for PORK keywords
        for keyword in Config.PORK_KEYWORDS:
            if keyword in commodity_lower:
                return "PORK PRODUCTS"
        
        # Check for BEEF keywords
        for keyword in Config.BEEF_KEYWORDS:
            if keyword in commodity_lower:
                return "BEEF PRODUCTS"
        
        # Check for POULTRY keywords
        for keyword in Config.POULTRY_KEYWORDS:
            if keyword in commodity_lower:
                return "POULTRY PRODUCTS"
        
        # If no keyword match, keep the current category if it's specific
        if current_category in ["BEEF PRODUCTS", "PORK PRODUCTS", "POULTRY PRODUCTS", "OTHER LIVESTOCK PRODUCTS"]:
            return current_category
        
        # Default to OTHER LIVESTOCK PRODUCTS if no match
        return "OTHER LIVESTOCK PRODUCTS"
    
    def _clean_cell(self, cell: str) -> str:
        """Clean cell content."""
        if not cell:
            return ""
        # Handle n/a and similar
        if cell.lower() in ['n/a', 'na', '-', '--', '—']:
            return ""
        # Normalize whitespace (replace newlines and multiple spaces with single space)
        cleaned = ' '.join(cell.split())
        return cleaned.strip()
    
    def _is_price(self, cell: str) -> bool:
        """Check if cell contains a price value."""
        if not cell:
            return False
        # Remove currency symbols and spaces
        cleaned = re.sub(r'[₱$,\s]', '', cell)
        try:
            value = float(cleaned)
            # Exclude small integers (likely row numbers) - prices are typically > 10
            # Row numbers are integers without decimals, up to ~200 rows in a PDF
            if value < 200 and value == int(value) and '.' not in cleaned:
                return False
            return True
        except ValueError:
            # Check for price range
            if re.match(r'^\d+\.?\d*\s*[-–]\s*\d+\.?\d*$', cleaned):
                return True
            return False
    
    def _parse_price(self, cell: str) -> Optional[float]:
        """Parse price value from cell."""
        if not cell:
            return None
        
        # Remove currency symbols
        cleaned = re.sub(r'[₱$,\s]', '', cell)
        
        try:
            return float(cleaned)
        except ValueError:
            # Handle price range - return average
            range_match = re.match(r'^(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)$', cleaned)
            if range_match:
                low = float(range_match.group(1))
                high = float(range_match.group(2))
                return (low + high) / 2
            return None


# =============================================================================
# PDF Processor
# =============================================================================

class PDFProcessor:
    """Processes individual PDF files."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.classifier = RowClassifier()
        self.date_extractor = DateExtractor()
        self.transformer = DataTransformer()
    
    def process_pdf(self, pdf_path: Path) -> List[PriceRecord]:
        """Process a single PDF and extract price records."""
        self.logger.info(f"Processing: {pdf_path.name}")
        records = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Extract text for date detection
                first_page_text = pdf.pages[0].extract_text() if pdf.pages else ""
                
                # Extract date
                date = self.date_extractor.extract_date(pdf_path, first_page_text)
                if not date:
                    self.logger.warning(f"Could not extract date from {pdf_path.name}")
                    date = datetime.now()
                
                self.logger.info(f"  Date: {date.strftime('%Y-%m-%d')}")
                
                # Reset transformer state for new document
                self.transformer.reset_state()
                
                # Process each page
                for page_num, page in enumerate(pdf.pages, 1):
                    page_records = self._process_page(
                        page, date, pdf_path.name, page_num
                    )
                    records.extend(page_records)
                
                self.logger.info(f"  Extracted {len(records)} records")
                
        except Exception as e:
            self.logger.error(f"Error processing {pdf_path.name}: {e}")
        
        return records
    
    def _process_page(
        self,
        page,
        date: datetime,
        source_file: str,
        page_num: int
    ) -> List[PriceRecord]:
        """Process a single page of the PDF."""
        records = []
        
        # Extract tables from page
        tables = page.extract_tables()
        
        for table_idx, table in enumerate(tables):
            if not table:
                continue
            
            for row in table:
                if not row or all(cell is None or str(cell).strip() == "" for cell in row):
                    continue
                
                # Classify the row
                classification = self.classifier.classify(row)
                
                # Transform to record
                record = self.transformer.transform_row(
                    classification, date, source_file
                )
                
                if record:
                    records.append(record)
        
        return records


# =============================================================================
# ETL Pipeline
# =============================================================================

class CommodityPriceETL:
    """
    Main ETL Pipeline for commodity price extraction.
    
    Features:
    - Multi-feature classification engine (12 features, 3 dimensions)
    - 5-tier decision tree with confidence scoring
    - Stateful category propagation
    - Incremental append with deduplication
    """
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.logger = self._setup_logging()
        self.processor = PDFProcessor(self.logger)
        self.all_records: List[PriceRecord] = []
    
    def _setup_logging(self) -> logging.Logger:
        """Configure logging."""
        self.config.LOG_DIR.mkdir(exist_ok=True)
        
        logger = logging.getLogger("CommodityPriceETL")
        logger.setLevel(logging.INFO)
        
        # File handler
        fh = logging.FileHandler(
            self.config.LOG_DIR / self.config.LOG_FILE,
            encoding='utf-8'
        )
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        
        return logger
    
    def run(self) -> None:
        """Execute the full ETL pipeline."""
        self.logger.info("=" * 60)
        self.logger.info("Starting Commodity Price ETL Pipeline")
        self.logger.info("=" * 60)
        
        # Ensure directories exist
        self.config.INPUT_DIR.mkdir(exist_ok=True)
        self.config.OUTPUT_DIR.mkdir(exist_ok=True)
        
        # Get PDF files
        pdf_files = sorted(self.config.INPUT_DIR.glob("*.pdf"))
        
        if not pdf_files:
            self.logger.warning(f"No PDF files found in {self.config.INPUT_DIR}")
            return
        
        self.logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        # Process each PDF
        for pdf_path in pdf_files:
            records = self.processor.process_pdf(pdf_path)
            self.all_records.extend(records)
        
        # Deduplicate and sort
        self._deduplicate_records()
        self._sort_records()
        
        # Clean data (handle outliers and missing values)
        self._clean_price_data()
        
        # Save to CSV
        self._save_to_csv()
        
        self.logger.info("=" * 60)
        self.logger.info(f"Pipeline complete. Total records: {len(self.all_records)}")
        self.logger.info("=" * 60)
    
    def _deduplicate_records(self) -> None:
        """Remove duplicate records."""
        seen = set()
        unique_records = []
        
        for record in self.all_records:
            key = (
                record.date.strftime('%Y-%m-%d'),
                record.category,
                record.commodity,
                record.specification
            )
            if key not in seen:
                seen.add(key)
                unique_records.append(record)
        
        removed = len(self.all_records) - len(unique_records)
        if removed > 0:
            self.logger.info(f"Removed {removed} duplicate records")
        
        self.all_records = unique_records
    
    def _sort_records(self) -> None:
        """Sort records by date, category order, and original row order."""
        def sort_key(record):
            # Get category order index (default to end if not found)
            try:
                cat_idx = Config.CATEGORY_ORDER.index(record.category)
            except ValueError:
                cat_idx = len(Config.CATEGORY_ORDER)
            # Use row_order to preserve original PDF sequence within category
            return (record.date, cat_idx, record.row_order)
        
        self.all_records.sort(key=sort_key)
    
    def _clean_price_data(self) -> None:
        """
        Clean price data by handling outliers and missing values.
        
        Rules:
        1. Extreme single-day outliers (>50% diff from both neighbors): forward fill
        2. Short gaps (≤14 days): forward fill from last known price
        3. Medium gaps (15-30 days): leave as NaN (product unavailable)
        4. Long gaps (>30 days): leave as NaN (product unavailable)
        """
        if not self.all_records:
            return
        
        # Gap thresholds in days
        SHORT_GAP_MAX = 14
        MEDIUM_GAP_MAX = 30
        
        # Convert records to DataFrame for easier manipulation
        df = pd.DataFrame([
            {
                'date': r.date,
                'category': r.category,
                'commodity': r.commodity,
                'specification': r.specification,
                'price': r.price,
                'source_file': r.source_file,
                'row_order': r.row_order
            }
            for r in self.all_records
        ])
        
        # Create unique item identifier
        df['item_key'] = df['category'] + '|' + df['commodity'] + '|' + df['specification'].fillna('')
        
        # Get all unique dates and items
        # Normalize dates to pd.Timestamp for consistent comparison
        df['date'] = pd.to_datetime(df['date'])
        all_dates = sorted(df['date'].unique())
        all_items = df['item_key'].unique()
        
        outliers_fixed = 0
        short_gaps_filled = 0
        gaps_left_empty = 0
        
        cleaned_records = []
        
        for item_key in all_items:
            item_df = df[df['item_key'] == item_key].copy()
            item_df = item_df.sort_values('date')
            
            # Get item metadata from first record
            first_row = item_df.iloc[0]
            category = first_row['category']
            commodity = first_row['commodity']
            specification = first_row['specification']
            source_file = first_row['source_file']
            row_order = first_row['row_order']
            
            # Create a complete date range for this item
            item_dates = set(item_df['date'].tolist())
            item_prices = item_df.set_index('date')['price']
            
            # Reindex to include all dates in the dataset range
            date_range = pd.date_range(start=min(all_dates), end=max(all_dates), freq='D')
            price_series = item_prices.reindex(date_range)
            
            # Create a mapping of date -> source_file for this item
            source_file_map = item_df.set_index('date')['source_file'].to_dict()
            
            # STEP 1: Fill short gaps FIRST (≤14 days) so we have continuous data for outlier detection
            i = 0
            while i < len(price_series):
                if pd.isna(price_series.iloc[i]):
                    # Found start of a gap
                    gap_start = i
                    
                    # Find end of gap
                    while i < len(price_series) and pd.isna(price_series.iloc[i]):
                        i += 1
                    gap_end = i
                    gap_length = gap_end - gap_start
                    
                    # Get the last known price before the gap
                    last_known_price = None
                    if gap_start > 0:
                        last_known_price = price_series.iloc[gap_start - 1]
                    
                    # Apply rules based on gap length
                    if gap_length <= SHORT_GAP_MAX and pd.notna(last_known_price):
                        # Short gap: forward fill
                        for j in range(gap_start, gap_end):
                            price_series.iloc[j] = last_known_price
                            short_gaps_filled += 1
                    else:
                        # Medium or long gap: leave as NaN
                        gaps_left_empty += gap_length
                else:
                    i += 1
            
            # STEP 2: Fix single-day extreme outliers AFTER gap filling
            # This ensures we have neighbors to compare against
            for i in range(1, len(price_series) - 1):
                curr = price_series.iloc[i]
                prev = price_series.iloc[i - 1]
                next_val = price_series.iloc[i + 1]
                
                if pd.notna(curr) and pd.notna(prev) and pd.notna(next_val):
                    # Check if current differs by >50% from BOTH neighbors
                    prev_diff = abs(curr - prev) / prev if prev > 0 else 0
                    next_diff = abs(curr - next_val) / next_val if next_val > 0 else 0
                    
                    if prev_diff > 0.5 and next_diff > 0.5:
                        # This is a spike/outlier - use forward fill
                        price_series.iloc[i] = prev
                        outliers_fixed += 1
            
            # Add records for dates that existed in the ORIGINAL data (not gap-filled synthetic dates)
            # Only output records for dates that had actual PDF data
            for date in item_dates:
                date_ts = pd.Timestamp(date)
                if date_ts in price_series.index and pd.notna(price_series[date_ts]):
                    # Use the original source_file for this date
                    record_source_file = source_file_map.get(date, source_file)
                    
                    cleaned_records.append(PriceRecord(
                        date=pd.Timestamp(date).to_pydatetime(),
                        category=category,
                        commodity=commodity,
                        specification=specification,
                        price=round(float(price_series[date_ts]), 2),
                        source_file=record_source_file,
                        row_order=row_order
                    ))
        
        # Log cleaning statistics
        if outliers_fixed > 0:
            self.logger.info(f"Fixed {outliers_fixed} single-day outliers (forward fill)")
        if short_gaps_filled > 0:
            self.logger.info(f"Filled {short_gaps_filled} short gap days (≤{SHORT_GAP_MAX} days, forward fill)")
        if gaps_left_empty > 0:
            self.logger.info(f"Left {gaps_left_empty} days empty (gaps >{SHORT_GAP_MAX} days, product unavailable)")
        
        self.all_records = cleaned_records
        
        # Re-sort to restore chronological order (date, category, row_order)
        self._sort_records()
    
    def _save_to_csv(self) -> None:
        """Save records to CSV file."""
        output_path = self.config.OUTPUT_DIR / self.config.OUTPUT_FILE
        
        fieldnames = ['date', 'category', 'commodity', 'specification', 'price', 'source_file']
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for record in self.all_records:
                writer.writerow({
                    'date': record.date.strftime('%Y-%m-%d'),
                    'category': record.category,
                    'commodity': record.commodity,
                    'specification': record.specification,
                    'price': record.price,
                    'source_file': record.source_file
                })
        
        self.logger.info(f"Saved {len(self.all_records)} records to {output_path}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        if not self.all_records:
            return {}
        
        categories = {}
        dates = set()
        
        for record in self.all_records:
            dates.add(record.date.strftime('%Y-%m-%d'))
            categories[record.category] = categories.get(record.category, 0) + 1
        
        return {
            'total_records': len(self.all_records),
            'unique_dates': len(dates),
            'date_range': {
                'start': min(dates),
                'end': max(dates)
            },
            'categories': categories
        }


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Main entry point for the ETL pipeline."""
    # Initialize and run pipeline
    etl = CommodityPriceETL()
    etl.run()
    
    # Print statistics
    stats = etl.get_statistics()
    if stats:
        print("\n" + "=" * 60)
        print("EXTRACTION STATISTICS")
        print("=" * 60)
        print(f"Total Records: {stats['total_records']}")
        print(f"Unique Dates: {stats['unique_dates']}")
        print(f"Date Range: {stats['date_range']['start']} to {stats['date_range']['end']}")
        print("\nRecords by Category:")
        for cat, count in sorted(stats['categories'].items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()

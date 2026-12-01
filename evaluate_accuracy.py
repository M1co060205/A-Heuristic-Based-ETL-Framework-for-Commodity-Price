"""
Accuracy Evaluation Script for Commodity Price ETL Pipeline

This script provides multiple methods to compute and analyze classification accuracy:
1. Proxy Metrics - Automated data quality validation
2. Confidence Analysis - Rule-by-rule classification analysis
3. Manual Annotation - True accuracy with labeled test data

Usage:
    python evaluate_accuracy.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import pdfplumber

from commodity_price_etl import RowClassifier, FeatureExtractor, RowType, Config


# =============================================================================
# Configuration
# =============================================================================

OUTPUT_CSV = Path("output/commodity_prices.csv")
SAMPLE_PDF_DIR = Path("input_pdfs")
TEST_LABELS_FILE = Path("test_labels.csv")


# =============================================================================
# Method 1: Proxy Metrics (Automated Data Quality)
# =============================================================================

def compute_proxy_accuracy(csv_path: Path = OUTPUT_CSV) -> dict:
    """
    Compute proxy accuracy metrics based on data quality validation.
    No manual labeling required - measures output validity.
    """
    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run the ETL pipeline first.")
        return {}
    
    df = pd.read_csv(csv_path)
    total = len(df)
    
    if total == 0:
        print("Error: CSV file is empty.")
        return {}
    
    print("=" * 60)
    print("PROXY ACCURACY METRICS (Data Quality Validation)")
    print("=" * 60)
    print(f"Total Records: {total:,}")
    print("-" * 60)
    
    metrics = {}
    
    # 1. Valid price ratio (prices should be positive and reasonable)
    valid_prices = df['price'].notna() & (df['price'] > 0) & (df['price'] < 50000)
    metrics['valid_prices'] = valid_prices.sum() / total * 100
    invalid_prices = df[~valid_prices]
    print(f"✓ Valid Prices (0 < price < 50000):  {metrics['valid_prices']:.2f}%")
    if len(invalid_prices) > 0:
        print(f"  → {len(invalid_prices)} invalid price records")
    
    # 2. Valid category ratio (should match known categories)
    known_categories = [
        "IMPORTED COMMERCIAL RICE", "LOCAL COMMERCIAL RICE", "CORN/CORN PRODUCTS",
        "FISH PRODUCTS", "BEEF PRODUCTS", "PORK PRODUCTS", "POULTRY PRODUCTS",
        "OTHER LIVESTOCK PRODUCTS", "LOWLAND VEGETABLES", "HIGHLAND VEGETABLES",
        "SPICES", "FRUITS", "LEGUMES", "OTHER BASIC COMMODITIES", "Unknown"
    ]
    valid_categories = df['category'].isin(known_categories)
    metrics['valid_categories'] = valid_categories.sum() / total * 100
    print(f"✓ Valid Categories:                  {metrics['valid_categories']:.2f}%")
    if (~valid_categories).sum() > 0:
        unknown_cats = df[~valid_categories]['category'].unique()
        print(f"  → Unknown categories: {list(unknown_cats)[:5]}")
    
    # 3. Valid date ratio
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
    valid_dates = df['date_parsed'].notna()
    metrics['valid_dates'] = valid_dates.sum() / total * 100
    print(f"✓ Valid Dates:                       {metrics['valid_dates']:.2f}%")
    
    # 4. Non-empty commodity names with reasonable length
    valid_commodities = (
        df['commodity'].notna() & 
        (df['commodity'].str.len() > 2) & 
        (df['commodity'].str.len() < 100)
    )
    metrics['valid_commodities'] = valid_commodities.sum() / total * 100
    print(f"✓ Valid Commodity Names:             {metrics['valid_commodities']:.2f}%")
    
    # 5. No garbage/header text in commodity names
    garbage_keywords = [
        'commodity', 'specification', 'prevailing', 'price range', 
        'unit', 'average', 'php', 'peso', '####', '****'
    ]
    has_garbage = df['commodity'].fillna('').str.lower().apply(
        lambda x: any(kw in x.lower() for kw in garbage_keywords)
    )
    metrics['no_garbage'] = (~has_garbage).sum() / total * 100
    print(f"✓ No Garbage Text in Commodities:    {metrics['no_garbage']:.2f}%")
    if has_garbage.sum() > 0:
        garbage_examples = df[has_garbage]['commodity'].head(3).tolist()
        print(f"  → Examples: {garbage_examples}")
    
    # 6. Specification field quality (can be empty, but shouldn't have garbage)
    spec_garbage = df['specification'].fillna('').str.lower().apply(
        lambda x: any(kw in x for kw in ['commodity', 'prevailing', '####'])
    )
    metrics['valid_specifications'] = (~spec_garbage).sum() / total * 100
    print(f"✓ Valid Specifications:              {metrics['valid_specifications']:.2f}%")
    
    # 7. Source file references valid PDFs
    valid_source = df['source_file'].str.endswith('.pdf')
    metrics['valid_source_files'] = valid_source.sum() / total * 100
    print(f"✓ Valid Source File References:      {metrics['valid_source_files']:.2f}%")
    
    # Calculate overall proxy accuracy
    print("-" * 60)
    overall = np.mean(list(metrics.values()))
    metrics['overall'] = overall
    print(f"★ OVERALL PROXY ACCURACY:            {overall:.2f}%")
    print("=" * 60)
    
    return metrics


# =============================================================================
# Method 2: Classification Confidence Analysis
# =============================================================================

def analyze_classification_confidence(pdf_dir: Path = SAMPLE_PDF_DIR, max_pdfs: int = 5) -> pd.DataFrame:
    """
    Analyze classification confidence across sample PDFs.
    Shows which rules are firing and their confidence distribution.
    """
    print("\n" + "=" * 60)
    print("CLASSIFICATION CONFIDENCE ANALYSIS")
    print("=" * 60)
    
    pdf_files = list(pdf_dir.glob("*.pdf"))[:max_pdfs]
    
    if not pdf_files:
        print(f"Error: No PDF files found in {pdf_dir}")
        return pd.DataFrame()
    
    print(f"Analyzing {len(pdf_files)} PDF files...")
    
    classifier = RowClassifier()
    results = []
    
    for pdf_path in pdf_files:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    for table_num, table in enumerate(tables):
                        if table:
                            for row_num, row in enumerate(table):
                                if row and any(cell for cell in row if cell):
                                    result = classifier.classify(row)
                                    results.append({
                                        'pdf': pdf_path.name,
                                        'page': page_num + 1,
                                        'row_type': result.row_type.value,
                                        'confidence': result.confidence,
                                        'rule': result.rule_applied,
                                        'category': result.category or '',
                                        'text': (result.features.raw_text[:60] + '...') 
                                                if result.features and len(result.features.raw_text) > 60 
                                                else (result.features.raw_text if result.features else '')
                                    })
        except Exception as e:
            print(f"  Error processing {pdf_path.name}: {e}")
    
    if not results:
        print("No classification results generated.")
        return pd.DataFrame()
    
    df = pd.DataFrame(results)
    
    # Distribution by row type
    print(f"\nTotal Rows Classified: {len(df):,}")
    print("\n1. ROW TYPE DISTRIBUTION:")
    print("-" * 40)
    type_counts = df['row_type'].value_counts()
    for row_type, count in type_counts.items():
        pct = count / len(df) * 100
        print(f"   {row_type:20s}: {count:5d} ({pct:5.1f}%)")
    
    # Confidence statistics by rule
    print("\n2. CONFIDENCE BY CLASSIFICATION RULE:")
    print("-" * 40)
    rule_stats = df.groupby('rule')['confidence'].agg(['mean', 'std', 'count'])
    rule_stats = rule_stats.sort_values('count', ascending=False)
    for rule, stats in rule_stats.iterrows():
        rule_short = rule.split(':')[0] if ':' in rule else rule[:30]
        print(f"   {rule_short:30s}: μ={stats['mean']:.2f}, σ={stats['std']:.2f}, n={int(stats['count'])}")
    
    # Confidence distribution
    print("\n3. CONFIDENCE DISTRIBUTION:")
    print("-" * 40)
    conf_bins = [(0.9, 1.0), (0.8, 0.9), (0.7, 0.8), (0.5, 0.7), (0.0, 0.5)]
    for low, high in conf_bins:
        count = ((df['confidence'] >= low) & (df['confidence'] < high)).sum()
        pct = count / len(df) * 100
        label = f"{low:.0%}-{high:.0%}"
        bar = "█" * int(pct / 2)
        print(f"   {label:10s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    # Low confidence cases (potential misclassifications)
    print("\n4. LOW CONFIDENCE CASES (<70%):")
    print("-" * 40)
    low_conf = df[df['confidence'] < 0.7].copy()
    print(f"   Total: {len(low_conf)} rows ({len(low_conf)/len(df)*100:.1f}%)")
    
    if len(low_conf) > 0:
        print("\n   Sample low-confidence rows:")
        for _, row in low_conf.head(5).iterrows():
            print(f"   • [{row['row_type']}] conf={row['confidence']:.2f}")
            print(f"     \"{row['text']}\"")
    
    # High confidence accuracy estimate
    high_conf = df[df['confidence'] >= 0.8]
    print(f"\n5. HIGH CONFIDENCE ESTIMATE:")
    print("-" * 40)
    print(f"   Rows with ≥80% confidence: {len(high_conf):,} ({len(high_conf)/len(df)*100:.1f}%)")
    print(f"   Average confidence (all):   {df['confidence'].mean():.2f}")
    print(f"   Average confidence (≥80%):  {high_conf['confidence'].mean():.2f}")
    
    print("=" * 60)
    
    return df


# =============================================================================
# Method 3: Manual Annotation Accuracy (Gold Standard)
# =============================================================================

def create_test_labels_template(pdf_dir: Path = SAMPLE_PDF_DIR, output_file: Path = TEST_LABELS_FILE, n_samples: int = 100):
    """
    Create a template CSV for manual annotation.
    User should fill in 'true_label' column with: category_header, data_row, table_header, noise
    """
    print("\n" + "=" * 60)
    print("CREATING MANUAL ANNOTATION TEMPLATE")
    print("=" * 60)
    
    pdf_files = list(pdf_dir.glob("*.pdf"))[:3]  # Sample from first 3 PDFs
    
    if not pdf_files:
        print(f"Error: No PDF files found in {pdf_dir}")
        return
    
    classifier = RowClassifier()
    samples = []
    
    for pdf_path in pdf_files:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        if table:
                            for row in table:
                                if row and any(cell for cell in row if cell):
                                    result = classifier.classify(row)
                                    # Join cells with | delimiter
                                    raw_text = '|'.join(str(c) if c else '' for c in row)
                                    samples.append({
                                        'raw_text': raw_text,
                                        'predicted_label': result.row_type.value,
                                        'predicted_confidence': result.confidence,
                                        'true_label': '',  # TO BE FILLED MANUALLY
                                        'source_pdf': pdf_path.name
                                    })
        except Exception as e:
            print(f"Error processing {pdf_path.name}: {e}")
    
    # Sample diverse rows (mix of types and confidence levels)
    df = pd.DataFrame(samples)
    
    # Stratified sampling: get samples from each predicted type
    sampled = []
    for label in df['predicted_label'].unique():
        label_df = df[df['predicted_label'] == label]
        n = min(n_samples // 4, len(label_df))
        sampled.append(label_df.sample(n=n, random_state=42))
    
    final_df = pd.concat(sampled).head(n_samples)
    final_df.to_csv(output_file, index=False)
    
    print(f"Created template: {output_file}")
    print(f"Total samples: {len(final_df)}")
    print(f"\nDistribution of predicted labels:")
    print(final_df['predicted_label'].value_counts())
    print(f"\nINSTRUCTIONS:")
    print(f"1. Open {output_file} in Excel/Google Sheets")
    print(f"2. Fill in 'true_label' column with one of:")
    print(f"   - category_header")
    print(f"   - data_row")
    print(f"   - table_header")
    print(f"   - noise")
    print(f"3. Save and run: compute_manual_accuracy()")
    print("=" * 60)


def compute_manual_accuracy(labels_file: Path = TEST_LABELS_FILE) -> dict:
    """
    Compute true accuracy using manually annotated test data.
    Requires test_labels.csv with 'true_label' column filled in.
    """
    print("\n" + "=" * 60)
    print("MANUAL ANNOTATION ACCURACY (Gold Standard)")
    print("=" * 60)
    
    if not labels_file.exists():
        print(f"Error: {labels_file} not found.")
        print(f"Run create_test_labels_template() first, then fill in true_label column.")
        return {}
    
    df = pd.read_csv(labels_file)
    
    # Check if true_label is filled
    if df['true_label'].isna().all() or (df['true_label'] == '').all():
        print("Error: 'true_label' column is empty. Please annotate the data first.")
        return {}
    
    # Filter to rows with labels
    labeled = df[df['true_label'].notna() & (df['true_label'] != '')]
    
    if len(labeled) == 0:
        print("Error: No labeled rows found.")
        return {}
    
    print(f"Labeled samples: {len(labeled)}")
    
    # Compute accuracy
    correct = (labeled['predicted_label'] == labeled['true_label']).sum()
    total = len(labeled)
    accuracy = correct / total * 100
    
    print(f"\n★ OVERALL ACCURACY: {accuracy:.2f}% ({correct}/{total})")
    
    # Confusion matrix
    print("\nCONFUSION MATRIX:")
    print("-" * 50)
    confusion = pd.crosstab(
        labeled['true_label'], 
        labeled['predicted_label'],
        margins=True
    )
    print(confusion)
    
    # Per-class metrics
    print("\nPER-CLASS METRICS:")
    print("-" * 50)
    classes = labeled['true_label'].unique()
    
    metrics = {}
    for cls in classes:
        true_pos = ((labeled['true_label'] == cls) & (labeled['predicted_label'] == cls)).sum()
        false_pos = ((labeled['true_label'] != cls) & (labeled['predicted_label'] == cls)).sum()
        false_neg = ((labeled['true_label'] == cls) & (labeled['predicted_label'] != cls)).sum()
        
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[cls] = {'precision': precision, 'recall': recall, 'f1': f1}
        print(f"   {cls:20s}: P={precision:.2f}, R={recall:.2f}, F1={f1:.2f}")
    
    # Misclassified examples
    misclassified = labeled[labeled['predicted_label'] != labeled['true_label']]
    if len(misclassified) > 0:
        print(f"\nMISCLASSIFIED EXAMPLES ({len(misclassified)} total):")
        print("-" * 50)
        for _, row in misclassified.head(5).iterrows():
            print(f"   Predicted: {row['predicted_label']}, Actual: {row['true_label']}")
            print(f"   Text: \"{row['raw_text'][:60]}...\"")
            print()
    
    print("=" * 60)
    
    return {
        'accuracy': accuracy,
        'total': total,
        'correct': correct,
        'per_class': metrics
    }


# =============================================================================
# Summary Report
# =============================================================================

def generate_full_report():
    """Generate a comprehensive accuracy report using all methods."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " COMMODITY PRICE ETL - ACCURACY EVALUATION REPORT ".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    
    # Method 1: Proxy Metrics
    proxy_metrics = compute_proxy_accuracy()
    
    # Method 2: Confidence Analysis
    confidence_df = analyze_classification_confidence(max_pdfs=3)
    
    # Method 3: Manual Accuracy (if available)
    if TEST_LABELS_FILE.exists():
        df = pd.read_csv(TEST_LABELS_FILE)
        if not df['true_label'].isna().all() and not (df['true_label'] == '').all():
            manual_metrics = compute_manual_accuracy()
        else:
            print("\n[Manual accuracy skipped - labels not filled in]")
            manual_metrics = {}
    else:
        print("\n[Manual accuracy skipped - no test_labels.csv]")
        manual_metrics = {}
    
    # Final Summary
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " FINAL SUMMARY ".center(58) + "║")
    print("╠" + "═" * 58 + "╣")
    
    if proxy_metrics:
        print(f"║  Proxy Accuracy (Data Quality):     {proxy_metrics.get('overall', 0):>6.2f}%".ljust(59) + "║")
    
    if not confidence_df.empty:
        avg_conf = confidence_df['confidence'].mean() * 100
        high_conf_pct = (confidence_df['confidence'] >= 0.8).mean() * 100
        print(f"║  Average Classification Confidence: {avg_conf:>6.2f}%".ljust(59) + "║")
        print(f"║  High Confidence Rate (≥80%):       {high_conf_pct:>6.2f}%".ljust(59) + "║")
    
    if manual_metrics:
        print(f"║  Manual Annotation Accuracy:        {manual_metrics.get('accuracy', 0):>6.2f}%".ljust(59) + "║")
    
    print("╚" + "═" * 58 + "╝")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "proxy":
            compute_proxy_accuracy()
        elif command == "confidence":
            analyze_classification_confidence()
        elif command == "create-template":
            create_test_labels_template()
        elif command == "manual":
            compute_manual_accuracy()
        elif command == "report":
            generate_full_report()
        else:
            print(f"Unknown command: {command}")
            print("Available commands: proxy, confidence, create-template, manual, report")
    else:
        # Default: run full report
        generate_full_report()

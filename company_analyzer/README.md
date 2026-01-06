# Company Comparative Analysis System

A comprehensive Python system for comparative analysis of companies within the same sector. The system identifies relevant differences across multiple dimensions: financial performance, strategic positioning, investments, expansion plans, and risk factors.

## Features

- **Multi-source Data Collection**: Financial APIs (yfinance, Alpha Vantage, FMP), SEC EDGAR filings, news aggregation
- **Advanced NLP Processing**: Entity extraction, topic modeling, sentiment analysis
- **Vector Storage**: FAISS/Chroma for semantic document search
- **Multi-dimensional Comparison**: 5 key dimensions with configurable weights
- **Interactive Dashboard**: Streamlit-based visualization and analysis
- **Comprehensive Reporting**: HTML/Markdown reports with visualizations

## Architecture

```
company_analyzer/
├── src/
│   ├── data_collection/      # Financial APIs, document scraping, news
│   ├── data_storage/         # Database models, vector store
│   ├── nlp_processing/       # NLP pipeline (NER, topics, sentiment)
│   ├── comparison_engine/    # Metrics, differences, benchmarking
│   ├── reporting/            # Reports and visualizations
│   └── utils/                # Configuration and helpers
├── tests/                    # Unit tests
├── app.py                    # Streamlit dashboard
└── requirements.txt
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd company_analyzer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_lg
```

## Configuration

Create a `.env` file in the project root:

```env
# Database
DATABASE_URL=sqlite:///company_analysis.db
# Or for PostgreSQL:
# DATABASE_URL=postgresql://user:password@localhost:5432/company_db

# API Keys (optional)
ALPHA_VANTAGE_API_KEY=your_key_here
FMP_API_KEY=your_key_here
NEWS_API_KEY=your_key_here

# Vector Store
VECTOR_STORE_TYPE=faiss  # or 'chroma'
VECTOR_STORE_PATH=./vector_store
```

## Quick Start

### Python API

```python
from src.analyzer import CompanyAnalyzer

# Initialize analyzer
analyzer = CompanyAnalyzer()

# Add companies to analyze
analyzer.add_company("AAPL", "Apple Inc.")
analyzer.add_company("MSFT", "Microsoft Corporation")

# Collect data
analyzer.collect_financial_data()
analyzer.collect_documents()

# Run comparison
result = analyzer.compare_companies("AAPL", "MSFT")

# Generate report
report = result.generate_report(format="html")
print(report)

# Get key differences
for diff in result.key_differences:
    print(f"{diff.metric}: {diff.explanation}")
```

### Streamlit Dashboard

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Comparison Dimensions

The system analyzes companies across 5 key dimensions:

1. **Financial Performance** (30% default weight)
   - Revenue growth, EBITDA margin, ROE, ROA
   - Debt ratios, current ratio, quick ratio

2. **Strategic Positioning** (25% default weight)
   - Market share, competitive advantages
   - Strategic initiatives and partnerships

3. **Investment Activity** (20% default weight)
   - R&D spending, CapEx intensity
   - M&A activity, strategic investments

4. **Expansion Plans** (15% default weight)
   - Geographic expansion, new markets
   - Product/service diversification

5. **Risk Factors** (10% default weight)
   - Regulatory risks, market risks
   - Operational and financial risks

## Key Components

### Data Collection

```python
from src.data_collection.financial_api import FinancialDataCollector

collector = FinancialDataCollector()
data = collector.get_financial_data("AAPL")
```

### NLP Processing

```python
from src.nlp_processing.entity_extraction import EntityExtractor
from src.nlp_processing.sentiment_analyzer import SentimentAnalyzer

extractor = EntityExtractor()
entities = extractor.extract_entities(document_text)

analyzer = SentimentAnalyzer()
sentiment = analyzer.analyze(text)
```

### Comparison Engine

```python
from src.comparison_engine.scoring_system import compare_companies

result = compare_companies(
    company_a_data,
    company_b_data,
    weights={'financial': 0.3, 'strategic': 0.25, ...}
)
```

### Reporting

```python
from src.reporting.report_generator import ComparativeReportGenerator

generator = ComparativeReportGenerator()
report = generator.generate(comparison_result, format="html")
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## API Reference

### CompanyAnalyzer

Main orchestrator class for the analysis pipeline.

| Method | Description |
|--------|-------------|
| `add_company(ticker, name)` | Add a company to analyze |
| `collect_financial_data()` | Fetch financial metrics |
| `collect_documents()` | Scrape SEC filings and documents |
| `compare_companies(ticker_a, ticker_b)` | Run comparative analysis |
| `get_peer_analysis(ticker)` | Benchmark against peer group |

### DimensionalScorer

Calculates scores across the 5 comparison dimensions.

| Method | Description |
|--------|-------------|
| `calculate_scores(metrics)` | Calculate dimension scores |
| `compare(metrics_a, metrics_b)` | Compare two companies |
| `normalize_to_peers(scores, peer_scores)` | Percentile ranking |

### DifferenceDetector

Identifies and explains significant differences.

| Method | Description |
|--------|-------------|
| `detect_significant_differences(a, b)` | Find all differences |
| `classify_impact(metric, diff)` | Assess difference impact |
| `get_explanation(difference)` | Generate explanation |

## Output Examples

### Comparison Score

```json
{
  "overall_score": 0.72,
  "dimension_scores": {
    "financial": 0.85,
    "strategic": 0.70,
    "investment": 0.65,
    "expansion": 0.68,
    "risk": 0.72
  },
  "relative_strength": "Company A",
  "key_advantages": ["Higher profitability", "Lower debt"]
}
```

### Key Difference

```json
{
  "metric": "ebitda_margin",
  "company_a_value": 0.32,
  "company_b_value": 0.18,
  "difference": 0.14,
  "impact": "HIGH",
  "explanation": "Company A demonstrates significantly higher operational efficiency..."
}
```

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

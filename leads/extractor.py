"""
leads/extractor.py
───────────────────
Lead generation pipeline:
  1. Data extraction  – from APIs or web scraping
  2. Cleaning         – normalise, deduplicate, validate
  3. Storage          – CSV + JSON with timestamps

Demonstrates both API-based (GitHub public API) and
scraping-based (requests + BeautifulSoup) extraction.
"""

from __future__ import annotations

import csv
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from bs4 import BeautifulSoup
from fake_useragent import UserAgent
from loguru import logger

from config.settings import get_settings

settings = get_settings()
ua = UserAgent()


# Simple DataFrame replacement for environments without pandas
class SimpleDataFrame:
    """Simple DataFrame-like class for basic operations."""

    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data
        self.columns = list(data[0].keys()) if data else []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.data]
        return self.data[key]

    def replace(self, old_value, new_value, inplace=True):
        for row in self.data:
            for key, value in row.items():
                if value == old_value:
                    row[key] = new_value

    def dropna(self, subset=None):
        """Remove rows with None/empty values in specified columns."""
        filtered_data = []
        for row in self.data:
            if subset:
                if all(row.get(col) not in [None, "", pd_NA] for col in subset):
                    filtered_data.append(row)
            else:
                if all(v not in [None, "", pd_NA] for v in row.values()):
                    filtered_data.append(row)
        self.data = filtered_data
        return self

    def drop_duplicates(self, subset=None, inplace=True):
        """Remove duplicate rows."""
        seen = set()
        filtered_data = []
        for row in self.data:
            if subset:
                key = tuple(row.get(col) for col in subset)
            else:
                key = tuple(row.values())
            if key not in seen:
                seen.add(key)
                filtered_data.append(row)
        self.data = filtered_data
        return self

    def to_csv(self, path: str, index=False):
        """Save to CSV."""
        with open(path, 'w', newline='', encoding='utf-8') as f:
            if self.data:
                writer = csv.DictWriter(f, fieldnames=self.columns)
                writer.writeheader()
                writer.writerows(self.data)

    @classmethod
    def read_csv(cls, path: str) -> 'SimpleDataFrame':
        """Read from CSV."""
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        return cls(data)

    def apply(self, func, axis=0):
        """Apply function to each row."""
        if axis == 1:  # apply to each row
            return [func(row) for row in self.data]
        else:
            raise NotImplementedError("Only axis=1 supported")

    def __setitem__(self, key, value):
        """Set column values."""
        if callable(value):
            for i, row in enumerate(self.data):
                row[key] = value(row)
        else:
            for row in self.data:
                row[key] = value

# Constants for pandas compatibility
pd_NA = "NA"

def notna(value):
    return value not in [None, "", pd_NA]


# ═══════════════════════════════════════════════════════════════════════════════
# Data Extraction
# ═══════════════════════════════════════════════════════════════════════════════

class LeadExtractor:
    """Fetch raw lead data from various sources."""

    # ── API-based extraction ──────────────────────────────────────────────────

    async def from_github_api(
        self,
        query: str = "machine learning",
        min_stars: int = 50,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        """
        Extract repository / org leads from GitHub public API.
        No auth needed for public data (60 req/hr).
        """
        url = "https://api.github.com/search/repositories"
        params = {
            "q": f"{query} stars:>{min_stars}",
            "sort": "stars",
            "per_page": min(limit, 100),
        }
        headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "AI-Agent-LeadGen/1.0",
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            items = resp.json().get("items", [])

        leads = []
        for item in items:
            leads.append({
                "source": "github_api",
                "name": item.get("full_name", ""),
                "description": item.get("description", ""),
                "url": item.get("html_url", ""),
                "stars": item.get("stargazers_count", 0),
                "language": item.get("language", ""),
                "owner_type": item.get("owner", {}).get("type", ""),
                "owner_url": item.get("owner", {}).get("html_url", ""),
                "created_at": item.get("created_at", ""),
                "updated_at": item.get("updated_at", ""),
                "topics": ", ".join(item.get("topics", [])),
                "extracted_at": datetime.utcnow().isoformat(),
            })

        logger.info(f"[LeadExtractor] GitHub API → {len(leads)} leads")
        return leads

    async def from_news_api(
        self,
        query: str,
        max_results: int = 20,
    ) -> List[Dict[str, Any]]:
        """Extract company/lead signals from news articles."""
        url = f"{settings.external_api_base_url}/everything"
        params = {
            "q": query,
            "pageSize": min(max_results, 100),
            "sortBy": "relevancy",
            "language": "en",
            "apiKey": settings.external_api_key,
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            articles = resp.json().get("articles", [])

        leads = []
        for a in articles:
            source = a.get("source", {})
            leads.append({
                "source": "news_api",
                "name": source.get("name", "Unknown"),
                "title": a.get("title", ""),
                "url": a.get("url", ""),
                "published_at": a.get("publishedAt", ""),
                "author": a.get("author", ""),
                "description": a.get("description", ""),
                "extracted_at": datetime.utcnow().isoformat(),
            })

        logger.info(f"[LeadExtractor] NewsAPI → {len(leads)} leads")
        return leads

    # ── Web scraping extraction ───────────────────────────────────────────────

    async def scrape_page(
        self,
        url: str,
        target_selector: str = "article",
    ) -> List[Dict[str, Any]]:
        """
        Generic page scraper.  Extracts title + description + link from
        article/card elements matching the CSS selector.
        """
        headers = {"User-Agent": ua.random}

        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "lxml")
        items = soup.select(target_selector)

        leads = []
        for item in items[:settings.max_scrape_pages * 10]:
            title_tag = item.find(["h1", "h2", "h3", "a"])
            desc_tag = item.find("p")
            link_tag = item.find("a", href=True)

            leads.append({
                "source": "web_scrape",
                "url_scraped": url,
                "title": title_tag.get_text(strip=True) if title_tag else "",
                "description": desc_tag.get_text(strip=True)[:300] if desc_tag else "",
                "link": link_tag["href"] if link_tag else "",
                "extracted_at": datetime.utcnow().isoformat(),
            })

        logger.info(f"[LeadExtractor] Scraped {url} → {len(leads)} items")
        time.sleep(settings.scrape_delay_seconds)  # polite crawl delay
        return leads

    # ── Demo/mock data ────────────────────────────────────────────────────────

    def generate_mock_leads(self, count: int = 50) -> List[Dict[str, Any]]:
        """Generate realistic mock leads for demo / testing."""
        companies = [
            ("TechNova AI", "AI solutions for enterprise", "technova.ai"),
            ("DataBridge Corp", "Data integration platform", "databridge.io"),
            ("CloudSync Ltd", "Multi-cloud orchestration", "cloudsync.com"),
            ("AutoFlow Systems", "Workflow automation SaaS", "autoflow.io"),
            ("NeuralPath Inc", "Deep learning consultancy", "neuralpath.ai"),
            ("Quantum Metrics", "Advanced analytics", "quantummetrics.co"),
            ("EdgeForce Labs", "Edge AI deployment", "edgeforce.ai"),
            ("PredictaX", "Predictive modeling tools", "predictax.com"),
            ("ByteVault", "Secure data storage", "bytevault.io"),
            ("AlgoMind", "Algorithm optimization", "algomind.dev"),
        ]
        industries = ["SaaS", "FinTech", "HealthTech", "EdTech", "LogiTech", "RetailTech"]
        sizes = ["1-10", "11-50", "51-200", "201-500", "500+"]

        import random, string
        random.seed(42)

        leads = []
        for i in range(count):
            co = companies[i % len(companies)]
            leads.append({
                "id": str(uuid.uuid4())[:8],
                "source": "mock_data",
                "company_name": f"{co[0]} {i // len(companies) + 1}" if i >= len(companies) else co[0],
                "description": co[1],
                "website": co[2],
                "industry": random.choice(industries),
                "company_size": random.choice(sizes),
                "contact_email": f"contact@{co[2]}",
                "linkedin_url": f"https://linkedin.com/company/{co[2].split('.')[0]}",
                "stars_rating": round(random.uniform(3.0, 5.0), 1),
                "annual_revenue_usd": random.choice([None, 500_000, 1_200_000, 5_000_000, 20_000_000]),
                "founded_year": random.randint(2010, 2023),
                "extracted_at": datetime.utcnow().isoformat(),
            })

        logger.info(f"[LeadExtractor] Generated {len(leads)} mock leads")
        return leads


# ═══════════════════════════════════════════════════════════════════════════════
# Data Cleaning
# ═══════════════════════════════════════════════════════════════════════════════

class LeadCleaner:
    """Normalise, validate, and deduplicate raw lead records."""

    EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}$")
    URL_RE = re.compile(r"^https?://")

    def clean(self, leads: List[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(leads)

        if df.empty:
            return df

        # Drop exact duplicates
        before = len(df)
        df = df.drop_duplicates()
        logger.info(f"[LeadCleaner] Dropped {before - len(df)} duplicate rows")

        # Strip whitespace from string columns
        str_cols = df.select_dtypes("object").columns
        df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())

        # Replace empty strings with NaN
        df.replace("", pd.NA, inplace=True)

        # Validate emails
        if "contact_email" in df.columns:
            df["email_valid"] = df["contact_email"].apply(
                lambda e: bool(self.EMAIL_RE.match(str(e))) if pd.notna(e) else False
            )

        # Validate URLs
        for url_col in ["website", "url", "link", "linkedin_url", "owner_url"]:
            if url_col in df.columns:
                df[f"{url_col}_valid"] = df[url_col].apply(
                    lambda u: bool(self.URL_RE.match(str(u))) if pd.notna(u) else False
                )

        # Completeness score
        df["completeness_score"] = df.apply(
            lambda row: round(row.notna().sum() / len(row) * 100, 1), axis=1
        )

        # Quality flag
        df["quality_tier"] = pd.cut(
            df["completeness_score"],
            bins=[0, 40, 70, 101],
            labels=["low", "medium", "high"],
        )

        logger.info(f"[LeadCleaner] Cleaned dataset: {len(df)} records")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
# Storage
# ═══════════════════════════════════════════════════════════════════════════════

class LeadStorage:
    """Persist lead DataFrames to CSV and JSON."""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or settings.leads_output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        df: pd.DataFrame,
        name: str = "leads",
        formats: List[str] = ("csv", "json"),
    ) -> Dict[str, str]:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        saved: Dict[str, str] = {}

        if "csv" in formats:
            path = self.output_dir / f"{name}_{ts}.csv"
            df.to_csv(path, index=False, quoting=csv.QUOTE_NONNUMERIC)
            saved["csv"] = str(path)
            logger.info(f"[LeadStorage] Saved CSV → {path}")

        if "json" in formats:
            path = self.output_dir / f"{name}_{ts}.json"
            records = df.where(df.notna(), None).to_dict("records")
            path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
            saved["json"] = str(path)
            logger.info(f"[LeadStorage] Saved JSON → {path}")

        return saved

    def load_latest(self, name: str = "leads") -> Optional[pd.DataFrame]:
        files = sorted(self.output_dir.glob(f"{name}_*.csv"), reverse=True)
        if not files:
            return None
        df = pd.read_csv(files[0])
        logger.info(f"[LeadStorage] Loaded {len(df)} records from {files[0]}")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline facade
# ═══════════════════════════════════════════════════════════════════════════════

class LeadPipeline:
    """One-call facade: extract → clean → store."""

    def __init__(self) -> None:
        self.extractor = LeadExtractor()
        self.cleaner = LeadCleaner()
        self.storage = LeadStorage()

    async def run_github(self, query: str = "machine learning", limit: int = 30) -> dict:
        raw = await self.extractor.from_github_api(query=query, limit=limit)
        return self._finish(raw, name=f"github_{query.replace(' ', '_')}")

    async def run_mock(self, count: int = 50) -> dict:
        raw = self.extractor.generate_mock_leads(count)
        return self._finish(raw, name="mock_leads")

    def _finish(self, raw: List[dict], name: str) -> dict:
        df = self.cleaner.clean(raw)
        paths = self.storage.save(df, name=name)
        # Replace NaN with None for JSON serialisation
        clean_df = df.where(df.notna(), None)
        summary = {
            "total_extracted": len(raw),
            "after_cleaning": len(df),
            "quality_distribution": {
                str(k): int(v)
                for k, v in df["quality_tier"].value_counts().items()
            } if "quality_tier" in df.columns else {},
            "saved_files": paths,
            "sample": clean_df.head(3).to_dict("records"),
        }
        return summary


# Singletons
lead_pipeline = LeadPipeline()
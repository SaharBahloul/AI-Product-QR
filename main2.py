import requests
import json
import time
from datetime import datetime
from anthropic import Anthropic
from enum import Enum
from typing import List, Dict, Optional
from dataclasses import dataclass

# ====================================================
# CONFIGURATION
# ====================================================

# Read Google API key from file
with open('google_api_key.txt', 'r') as f:
    GOOGLE_API_KEY = f.read().strip()

# Read Anthropic API key from environment or file
import os
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')
if not ANTHROPIC_API_KEY:
    try:
        with open('anthropic_api_key.txt', 'r') as f:
            ANTHROPIC_API_KEY = f.read().strip()
    except FileNotFoundError:
        raise ValueError("Anthropic API key not found. Set ANTHROPIC_API_KEY env var or create anthropic_api_key.txt")

ANTHROPIC_CLIENT = Anthropic(api_key=ANTHROPIC_API_KEY)

# ====================================================
# PAIN POINT CATEGORY ENUMS (STRICT SCHEMA)
# ====================================================

class PainPointCategory(Enum):
    """
    Strict enumeration of pain point categories.
    These are the ONLY categories the LLM is allowed to use.
    """
    # PRODUCT/INFORMATION PAIN POINTS (Potential Good Fit)
    LANGUAGE_CULTURAL_UNDERSTANDING = "language_cultural_understanding"
    INGREDIENT_CONFUSION = "ingredient_confusion"
    ALLERGEN_DIETARY_INFORMATION = "allergen_dietary_information"
    PRODUCT_DIFFERENTIATION_DIFFICULTY = "product_differentiation_difficulty"
    PRODUCT_QUALITY_AUTHENTICITY = "product_quality_authenticity"
    USAGE_STORAGE_FRESHNESS = "usage_storage_freshness"
    ALCOHOL_PRESENCE = "alcohol_presence"
    PORTION_SIZE_EXPECTATION = "portion_size_expectation"
    CUSTOMIZATION_UNCLEAR = "customization_unclear"
    MISSING_LABELS_DESCRIPTIONS = "missing_labels_descriptions"
    REPEATED_QUESTIONS = "repeated_questions"
    
    # OPERATIONAL PAIN POINTS (Not a Fit)
    PRICE_COMPLAINT = "price_complaint"
    QUEUE_WAIT_TIME = "queue_wait_time"
    STAFF_ATTITUDE = "staff_attitude"
    SEATING_SPACE = "seating_space"
    PARKING_LOCATION = "parking_location"
    OPENING_HOURS = "opening_hours"


# Strategic mapping: Which categories are good fit for Talking Product AI
GOOD_FIT_CATEGORIES = {
    PainPointCategory.LANGUAGE_CULTURAL_UNDERSTANDING,
    PainPointCategory.INGREDIENT_CONFUSION,
    PainPointCategory.ALLERGEN_DIETARY_INFORMATION,
    PainPointCategory.PRODUCT_DIFFERENTIATION_DIFFICULTY,
    PainPointCategory.PRODUCT_QUALITY_AUTHENTICITY,
    PainPointCategory.USAGE_STORAGE_FRESHNESS,
    PainPointCategory.ALCOHOL_PRESENCE,
    PainPointCategory.PORTION_SIZE_EXPECTATION,
    PainPointCategory.CUSTOMIZATION_UNCLEAR,
    PainPointCategory.MISSING_LABELS_DESCRIPTIONS,
    PainPointCategory.REPEATED_QUESTIONS,
}

NOT_FIT_CATEGORIES = {
    PainPointCategory.PRICE_COMPLAINT,
    PainPointCategory.QUEUE_WAIT_TIME,
    PainPointCategory.STAFF_ATTITUDE,
    PainPointCategory.SEATING_SPACE,
    PainPointCategory.PARKING_LOCATION,
    PainPointCategory.OPENING_HOURS,
}

# Business weights for each GOOD FIT category
# These weights reflect strategic importance and solvability via Talking Product AI
CATEGORY_WEIGHTS = {
    PainPointCategory.LANGUAGE_CULTURAL_UNDERSTANDING: 5.0,  # High impact, directly solvable
    PainPointCategory.INGREDIENT_CONFUSION: 4.5,
    PainPointCategory.ALLERGEN_DIETARY_INFORMATION: 5.0,  # Critical for safety/trust
    PainPointCategory.PRODUCT_DIFFERENTIATION_DIFFICULTY: 4.0,
    PainPointCategory.PRODUCT_QUALITY_AUTHENTICITY: 3.5,
    PainPointCategory.USAGE_STORAGE_FRESHNESS: 3.0,
    PainPointCategory.ALCOHOL_PRESENCE: 4.0,  # Important for religious/personal reasons
    PainPointCategory.PORTION_SIZE_EXPECTATION: 2.5,
    PainPointCategory.CUSTOMIZATION_UNCLEAR: 3.0,
    PainPointCategory.MISSING_LABELS_DESCRIPTIONS: 4.5,
    PainPointCategory.REPEATED_QUESTIONS: 4.0,  # Reduces staff burden
}


@dataclass
class PainPoint:
    """Structured pain point detected by LLM"""
    category: PainPointCategory
    count: int
    confidence: float
    evidence: List[str]
# ====================================================
# DATA COLLECTION - GOOGLE PLACES API
# ====================================================

def search_bakeries_in_paris(max_results: Optional[int] = None) -> List[Dict]:
    """
    Search for all bakeries/boulangeries/pâtisseries in Paris using Google Places API.
    
    LIMITATIONS:
    - Google Places API returns maximum ~60 results per query (3 pages of 20)
    - Results are ranked by relevance, not exhaustive
    
    Args:
        max_results: Optional limit on total results (for testing)
    
    Returns:
        List of place dictionaries with basic info
    """
    print("🔍 Searching for bakeries in Paris...")
    
    all_places = []
    search_queries = [
        "boulangerie Paris France",
        "pâtisserie Paris France",
        "bakery Paris France"
    ]
    
    seen_place_ids = set()
    
    for query in search_queries:
        print(f"  Searching: {query}")
        
        url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
        params = {
            "query": query,
            "key": GOOGLE_API_KEY
        }
        
        page_count = 0
        while True:
            response = requests.get(url, params=params)
            data = response.json()
            
            if data.get('status') not in ['OK', 'ZERO_RESULTS']:
                print(f"  ⚠️  API Status: {data.get('status')} - {data.get('error_message', '')}")
                break
            
            results = data.get('results', [])
            if not results:
                break
            
            for place in results:
                place_id = place.get('place_id')
                if place_id and place_id not in seen_place_ids:
                    seen_place_ids.add(place_id)
                    all_places.append({
                        'place_id': place_id,
                        'name': place.get('name'),
                        'address': place.get('formatted_address'),
                        'rating': place.get('rating'),
                        'user_ratings_total': place.get('user_ratings_total', 0)
                    })
                    
                    if max_results and len(all_places) >= max_results:
                        print(f"  ✅ Reached max_results limit: {max_results}")
                        return all_places
            
            page_count += 1
            
            # Check for next page
            next_page_token = data.get('next_page_token')
            if next_page_token and page_count < 3:  # Google limits to 3 pages
                time.sleep(2)  # Required delay for next_page_token to become valid
                params = {
                    "pagetoken": next_page_token,
                    "key": GOOGLE_API_KEY
                }
            else:
                break
    
    print(f"✅ Found {len(all_places)} unique bakeries")
    return all_places


def get_place_details_and_reviews(place_id: str) -> Optional[Dict]:
    """
    Fetch detailed information and reviews for a specific place.
    
    LIMITATIONS:
    - Google Places API returns maximum 5 "most relevant" reviews per place
    - Reviews are NOT exhaustive or chronologically complete
    - "Most relevant" is determined by Google's algorithm (helpfulness, recency, etc.)
    
    
    Args:
        place_id: Google Place ID
    
    Returns:
        Dictionary with place details and reviews, or None if failed
    """
    url = "https://maps.googleapis.com/maps/api/place/details/json"
    params = {
        "place_id": place_id,
        "fields": "name,formatted_address,rating,user_ratings_total,reviews",
        "key": GOOGLE_API_KEY,
    }
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        
        if data.get('status') != 'OK':
            print(f"    ⚠️  Failed to fetch details: {data.get('status')}")
            return None
        
        result = data.get('result', {})
        reviews = result.get('reviews', [])
        
        return {
            'name': result.get('name'),
            'address': result.get('formatted_address'),
            'rating': result.get('rating'),
            'total_reviews': result.get('user_ratings_total', 0),
            'reviews': reviews,
            'reviews_fetched': len(reviews)  # Actual count fetched (max 5)
        }
    except Exception as e:
        print(f"    ⚠️  Error: {e}")
        return None


def collect_all_bakery_data(max_bakeries: Optional[int] = None) -> List[Dict]:
    """
    Main data collection orchestrator.
    
    Args:
        max_bakeries: Optional limit for testing (e.g., 10 for quick validation)
    
    Returns:
        List of bakery dictionaries with enriched data
    """
    bakeries = search_bakeries_in_paris(max_results=max_bakeries)
    
    print(f"\n📥 Fetching details and reviews for {len(bakeries)} bakeries...")
    print(f"⚠️  NOTE: Google API returns max 5 most relevant reviews per location")
    
    enriched_bakeries = []
    
    for i, bakery in enumerate(bakeries, 1):
        print(f"  [{i}/{len(bakeries)}] {bakery['name']}")
        
        details = get_place_details_and_reviews(bakery['place_id'])
        
        if details and details['reviews']:  # Only include if we have reviews
            enriched_bakeries.append({
                'place_id': bakery['place_id'],
                'name': details['name'],
                'address': details['address'],
                'rating': details['rating'],
                'total_reviews': details['total_reviews'],
                'reviews_fetched': details['reviews_fetched'],
                'reviews': details['reviews']
            })
        
        # Rate limiting - respect API quotas
        time.sleep(0.3)
    
    print(f"✅ Collected data for {len(enriched_bakeries)} bakeries with reviews")
    
    # Save raw data for reproducibility
    with open('raw_bakery_data.json', 'w', encoding='utf-8') as f:
        json.dump(enriched_bakeries, f, ensure_ascii=False, indent=2)
    
    return enriched_bakeries
# ====================================================
# LLM ANALYSIS - PATTERN RECOGNITION ONLY
# ====================================================

def build_llm_prompt(bakery_name: str, reviews: List[Dict]) -> str:
    """
    Construct LLM prompt with strict JSON schema enforcement.
    
    The LLM is ONLY responsible for:
    - Detecting patterns in reviews
    - Counting occurrences
    - Extracting evidence quotes
    - Assigning confidence scores
    
    The LLM is NOT responsible for:
    - Deciding GOOD_FIT vs NOT_FIT (done in Python)
    - Business scoring (done in Python)
    - Strategic prioritization (done in Python)
    """
    
    # Prepare reviews text
    reviews_text = ""
    for i, review in enumerate(reviews, 1):
        text = review.get('text', '')
        rating = review.get('rating', 'N/A')
        reviews_text += f"\n[Review {i}, Rating: {rating}/5]\n{text}\n"
    
    # Build category list with descriptions
    category_descriptions = """
ALLOWED CATEGORIES (use EXACT enum values):

PRODUCT/INFORMATION CATEGORIES:
- "language_cultural_understanding": Menu/products only in French, non-French speakers struggling, staff only speaks French
- "ingredient_confusion": Don't know what ingredients are used, unclear fillings, surprise ingredients
- "allergen_dietary_information": Gluten-free, nuts, lactose, vegan info missing or unclear
- "product_differentiation_difficulty": Hard to choose between products, products look similar, unclear differences
- "product_quality_authenticity": Questions about butter vs margarine, artisanal vs industrial, ingredient origin/quality
- "usage_storage_freshness": How long does it last, storage instructions, best time to eat
- "alcohol_presence": Alcohol in pastries not disclosed clearly
- "portion_size_expectation": Unclear portion sizes, serving expectations
- "customization_unclear": Uncertainty about what can be customized or removed
- "missing_labels_descriptions": No labels, no written descriptions on products
- "repeated_questions": Reviews explicitly mention customers/everyone asking same questions

OPERATIONAL CATEGORIES (track but separate):
- "price_complaint": Price too high
- "queue_wait_time": Long wait, slow service
- "staff_attitude": Rude or unfriendly staff
- "seating_space": Seating issues, small shop
- "parking_location": Parking or location issues
- "opening_hours": Hours of operation complaints

DO NOT CATEGORIZE:
- Taste preferences ("too sweet", "not sweet enough")
- Personal opinions without clear info gap
- Ambience/vibe/decor
- Emotional language alone without specific problem
"""

    prompt = f"""You are a data analyst extracting structured pain points from bakery reviews.

Bakery: {bakery_name}

Reviews:
{reviews_text}

TASK:
Analyze reviews and detect pain points. For each pain point found:

1. Assign category (use EXACT enum value from list below)
2. Count how many reviews mention it
3. Provide confidence score (0.0-1.0) based on clarity/explicitness of mentions
4. Extract 1-3 supporting quotes (keep quotes SHORT, under 100 chars each)

{category_descriptions}

OUTPUT FORMAT:
Return ONLY valid JSON. No markdown. No explanation. No preamble.

{{
  "pain_points": [
    {{
      "category": "language_cultural_understanding",
      "count": 3,
      "confidence": 0.85,
      "evidence": ["quote1", "quote2"]
    }}
  ]
}}

If NO pain points found, return: {{"pain_points": []}}

STRICT RULES:
- Use ONLY the enum values listed above
- One pain point entry per category (combine multiple mentions)
- Confidence reflects how explicit/clear the pain point is in reviews
- Skip ambiguous or unclear signals
- Do NOT make assumptions beyond what reviews state

Begin analysis:"""

    return prompt


def analyze_bakery_with_llm(bakery_data: Dict) -> Dict:
    """
    Use LLM for pattern recognition in reviews.
    
    Returns raw LLM analysis - NO business logic applied here.
    """
    
    bakery_name = bakery_data['name']
    reviews = bakery_data['reviews']
    
    if not reviews:
        return {'pain_points': [], 'raw_response': None}
    
    prompt = build_llm_prompt(bakery_name, reviews)
    
    try:
        response = ANTHROPIC_CLIENT.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4000,
            temperature=0,  # Deterministic output for structured extraction
            messages=[{"role": "user", "content": prompt}]
        )
        
        response_text = response.content[0].text.strip()
        
        # Handle potential markdown code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        analysis = json.loads(response_text)
        
        # Validate enum values
        validated_pain_points = []
        for pp in analysis.get('pain_points', []):
            try:
                category_enum = PainPointCategory(pp['category'])
                validated_pain_points.append({
                    'category': category_enum.value,
                    'count': pp.get('count', 1),
                    'confidence': pp.get('confidence', 0.5),
                    'evidence': pp.get('evidence', [])[:3]  # Max 3 quotes
                })
            except ValueError:
                print(f"    ⚠️  Invalid category '{pp['category']}' - skipping")
                continue
        
        return {
            'pain_points': validated_pain_points,
            'raw_response': response_text
        }
    
    except json.JSONDecodeError as e:
        print(f"    ⚠️  JSON parsing error for {bakery_name}: {e}")
        return {'pain_points': [], 'raw_response': response_text if 'response_text' in locals() else None}
    except Exception as e:
        print(f"    ⚠️  Error analyzing {bakery_name}: {e}")
        return {'pain_points': [], 'raw_response': None}


def analyze_all_bakeries(bakeries_data: List[Dict]) -> List[Dict]:
    """
    Orchestrate LLM analysis across all bakeries.
    """
    print(f"\n Analyzing reviews with Claude AI (pattern recognition only)...")
    
    analyzed_bakeries = []
    
    for i, bakery in enumerate(bakeries_data, 1):
        print(f"  [{i}/{len(bakeries_data)}] Analyzing {bakery['name']}...")
        
        llm_analysis = analyze_bakery_with_llm(bakery)
        
        analyzed_bakeries.append({
            **bakery,
            'llm_analysis': llm_analysis
        })
        
        # Rate limiting for Anthropic API
        time.sleep(1)
    
    # Save analyzed data
    with open('analyzed_bakery_data.json', 'w', encoding='utf-8') as f:
        json.dump(analyzed_bakeries, f, ensure_ascii=False, indent=2)
    
    print(f"✅ LLM analysis complete for {len(analyzed_bakeries)} bakeries")
    return analyzed_bakeries
# ====================================================
# BUSINESS LOGIC - MAPPING, SCORING, CLASSIFICATION
# ====================================================

def map_pain_point_to_fit_type(category_value: str) -> str:
    """
    Strategic mapping: Is this pain point addressable by Talking Product AI?
    
    This is a BUSINESS DECISION, not an LLM decision.
    """
    try:
        category = PainPointCategory(category_value)
        
        if category in GOOD_FIT_CATEGORIES:
            return "GOOD_FIT"
        elif category in NOT_FIT_CATEGORIES:
            return "NOT_FIT"
        else:
            return "UNKNOWN"
    except ValueError:
        return "UNKNOWN"


def get_category_weight(category_value: str) -> float:
    """
    Business-defined weight for each category.
    Higher weight = higher strategic value / easier to solve with Talking Product AI.
    """
    try:
        category = PainPointCategory(category_value)
        return CATEGORY_WEIGHTS.get(category, 0.0)
    except ValueError:
        return 0.0


def calculate_bakery_fit_score(bakery_data: Dict) -> Dict:
    """
    SCORING LOGIC - fully transparent and deterministic.
    
    Formula:
    For each GOOD_FIT pain point:
        point_score = (count / total_reviews) * confidence * category_weight
    
    Total score = sum of all point_scores
    
    Classification thresholds (tunable based on business needs):
    - STRONG FIT: score >= 1.5 AND at least 2 distinct good_fit categories
    - WEAK FIT: score >= 0.75 AND at least 1 good_fit category
    - NOT FIT: below thresholds
    """
    
    llm_analysis = bakery_data.get('llm_analysis', {})
    pain_points = llm_analysis.get('pain_points', [])
    total_reviews = len(bakery_data.get('reviews', []))
    
    if total_reviews == 0:
        return {
            'score': 0.0,
            'classification': '❌ NOT A FIT',
            'reasoning': 'No reviews available for analysis',
            'good_fit_categories': [],
            'score_breakdown': []
        }
    
    total_score = 0.0
    good_fit_categories = set()
    score_breakdown = []
    
    for pain_point in pain_points:
        category_value = pain_point['category']
        fit_type = map_pain_point_to_fit_type(category_value)
        
        if fit_type == "GOOD_FIT":
            count = pain_point['count']
            confidence = pain_point['confidence']
            weight = get_category_weight(category_value)
            
            # Calculate normalized score
            frequency = count / total_reviews
            point_score = frequency * confidence * weight
            
            total_score += point_score
            good_fit_categories.add(category_value)
            
            score_breakdown.append({
                'category': category_value,
                'count': count,
                'frequency': round(frequency, 2),
                'confidence': confidence,
                'weight': weight,
                'point_score': round(point_score, 2)
            })
    
    # Classification logic
    num_good_fit_categories = len(good_fit_categories)
    
    if total_score >= 1.5 and num_good_fit_categories >= 2:
        classification = '✅ STRONG FIT'
    elif total_score >= 0.75 and num_good_fit_categories >= 1:
        classification = '⚠️ WEAK FIT'
    else:
        classification = '❌ NOT A FIT'
    
    return {
        'score': round(total_score, 2),
        'classification': classification,
        'good_fit_categories': list(good_fit_categories),
        'num_good_fit_categories': num_good_fit_categories,
        'score_breakdown': score_breakdown,
        'reasoning': f"Score: {round(total_score, 2)} from {num_good_fit_categories} good-fit categories"
    }


def create_shortlist(analyzed_bakeries: List[Dict], top_n: int = 10) -> tuple:
    """
    Score all bakeries and create prioritized shortlist.
    
    Returns:
        (shortlist, all_scored_bakeries)
    """
    print(f"\n Scoring bakeries using business logic...")
    
    scored_bakeries = []
    
    for bakery in analyzed_bakeries:
        fit_analysis = calculate_bakery_fit_score(bakery)
        
        scored_bakeries.append({
            **bakery,
            'fit_score': fit_analysis['score'],
            'classification': fit_analysis['classification'],
            'good_fit_categories': fit_analysis['good_fit_categories'],
            'num_good_fit_categories': fit_analysis['num_good_fit_categories'],
            'score_breakdown': fit_analysis['score_breakdown'],
            'fit_reasoning': fit_analysis['reasoning']
        })
    
    # Sort by fit score (descending)
    scored_bakeries.sort(key=lambda x: x['fit_score'], reverse=True)
    
    # Shortlist: Top N STRONG FIT bakeries
    shortlist = [b for b in scored_bakeries if '✅ STRONG FIT' in b['classification']][:top_n]
    
    strong_count = len([b for b in scored_bakeries if '✅ STRONG FIT' in b['classification']])
    weak_count = len([b for b in scored_bakeries if '⚠️ WEAK FIT' in b['classification']])
    
    print(f"✅ Scoring complete:")
    print(f"   - Strong Fit: {strong_count}")
    print(f"   - Weak Fit: {weak_count}")
    print(f"   - Shortlist: Top {len(shortlist)} bakeries")
    
    # Save scored data
    with open('scored_bakeries.json', 'w', encoding='utf-8') as f:
        json.dump(scored_bakeries, f, ensure_ascii=False, indent=2)
    
    return shortlist, scored_bakeries
# ====================================================
# REPORT GENERATION
# ====================================================

def get_category_display_name(category_value: str) -> str:
    """Convert enum value to human-readable name"""
    return category_value.replace('_', ' ').title()


def explain_category_fit(category_value: str) -> str:
    """Explain why a category is/isn't a fit for Talking Product AI"""
    explanations = {
        "language_cultural_understanding": "Talking Product AI provides multilingual product information via QR codes, eliminating language barriers",
        "ingredient_confusion": "Complete ingredient lists accessible 24/7 via QR codes, ensuring transparency",
        "allergen_dietary_information": "Clear allergen warnings and dietary information (vegan, gluten-free, etc.) consistently available",
        "product_differentiation_difficulty": "Detailed product descriptions with photos help customers understand differences",
        "product_quality_authenticity": "Transparent sourcing, production methods, and ingredient quality information",
        "usage_storage_freshness": "Clear storage instructions, shelf life, and optimal consumption timing",
        "alcohol_presence": "Explicit disclosure of alcohol content in products",
        "portion_size_expectation": "Detailed product specifications including size and serving information",
        "customization_unclear": "Clear documentation of customization options and limitations",
        "missing_labels_descriptions": "QR codes provide instant product information where physical labels are missing",
        "repeated_questions": "Self-service information reduces staff burden from repetitive questions",
        "price_complaint": "Talking Product AI doesn't address pricing strategy",
        "queue_wait_time": "Operational issue requiring staffing/process improvements",
        "staff_attitude": "HR/training issue, not information access problem",
        "seating_space": "Physical space limitation, not information problem",
        "parking_location": "Real estate/location issue outside product scope",
        "opening_hours": "Operational hours decision, not solvable via product information",
    }
    return explanations.get(category_value, "No explanation available")


def generate_markdown_report(shortlist: List[Dict], all_scored_bakeries: List[Dict]) -> str:
    print("\n Generating report...")

    total_analyzed = len(all_scored_bakeries)
    strong_fit_count = len([b for b in all_scored_bakeries if '✅ STRONG FIT' in b['classification']])
    weak_fit_count = len([b for b in all_scored_bakeries if '⚠️ WEAK FIT' in b['classification']])
    not_fit_count = total_analyzed - strong_fit_count - weak_fit_count
    total_reviews_analyzed = sum(len(b.get('reviews', [])) for b in all_scored_bakeries)

    report = f"""# Bakery Pain Point Analysis for Talking Product AI
## Paris Boulangeries & Pâtisseries

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary

- **Total Bakeries Analyzed:** {total_analyzed}
- **Total Reviews Analyzed:** {total_reviews_analyzed}
- **Strong Fit Bakeries:** {strong_fit_count} ✅
- **Weak Fit Bakeries:** {weak_fit_count} ⚠️
- **Not Fit Bakeries:** {not_fit_count} ❌

**Key Finding:** {strong_fit_count} bakeries show clear, recurring pain points that Talking Product AI directly addresses through multilingual product information, ingredient transparency, and self-service knowledge access.

---

## 1. Methodology
"""

    report += """
### 1.1 Scope Definition

**Industry:** Boulangeries, Pâtisseries, Bakeries  
**Location:** Paris, France  
**Search Strategy:** Google Places API text search across 3 query variations
"""

    report += """
### 1.2 Data Collection Process

**Step 1: Retailer Discovery**
- Used Google Places Text Search API with queries: "boulangerie Paris", "pâtisserie Paris", "bakery Paris"
- Deduplicated results by place_id
- **Limitation:** Google Places API returns ~60 max results per query type (relevance-ranked, not exhaustive)

**Step 2: Review Collection**
- Fetched detailed information for each place using Place Details API
- Retrieved customer reviews for analysis
- **Critical Limitation:** Google Places API provides maximum 5 "most relevant" reviews per location
- "Most relevant" determined by Google's algorithm (helpfulness, recency, rating distribution)
"""

    report += """
### 1.3 Analysis Approach

**Phase 1: Pattern Recognition (LLM)**
- Claude AI (Sonnet 4) analyzes review text for pain point patterns
- LLM does NOT make business decisions

**Phase 2: Business Logic (Python)**
- Strategic mapping + deterministic scoring
"""

    report += """
### 1.4 Pain Point Categories (Enum Schema)

**GOOD FIT Categories**
"""

    for category in GOOD_FIT_CATEGORIES:
        report += f"\n- **{get_category_display_name(category.value)}** (Weight: {CATEGORY_WEIGHTS.get(category)}): {explain_category_fit(category.value)}"

    report += "\n\n**NOT FIT Categories**\n"

    for category in NOT_FIT_CATEGORIES:
        report += f"\n- **{get_category_display_name(category.value)}**: {explain_category_fit(category.value)}"

    report += f"""

---

## 3. Top {len(shortlist)} Shortlisted Bakeries
"""

    for rank, bakery in enumerate(shortlist, 1):
        report += f"""
### {rank}. {bakery['name']} {bakery['classification']}

**Location:** {bakery.get('address')}
**Google Rating:** {bakery.get('rating')}
**Reviews Analyzed:** {bakery.get('reviews_fetched')}
**Fit Score:** {bakery['fit_score']}

"""

    report += f"""
---

## 6. Conclusion

This analysis identified {strong_fit_count} high-potential bakeries in Paris where Talking Product AI can address concrete, recurring customer pain points.

---

**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    return report


def save_report(report_content: str) -> str:
    filename = f"bakery_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(report_content)
    print(f"✅ Report saved: {filename}")
    return filename


# ====================================================
# MAIN EXECUTION PIPELINE
# ====================================================

def main(max_bakeries: Optional[int] = None):
    print("=" * 70)
    print("BAKERY ANALYSIS PIPELINE - TALKING PRODUCT AI")
    print("=" * 70)

    bakeries = collect_all_bakery_data(max_bakeries=max_bakeries)
    analyzed = analyze_all_bakeries(bakeries)
    shortlist, all_scored = create_shortlist(analyzed)

    report = generate_markdown_report(shortlist, all_scored)
    save_report(report)


if __name__ == "__main__":
    main(max_bakeries=10)


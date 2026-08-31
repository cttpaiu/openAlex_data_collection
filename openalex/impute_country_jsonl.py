#!/usr/bin/env python3
"""
OpenAlex JSONL Country Imputation
=================================

Impute missing country information BEFORE JSONL -> CSV -> DuckDB.

The program works directly on OpenAlex authorships.

Main cases handled:

1. Institution has country_code
       -> keep it

2. Institution exists but country_code is missing
       -> try ROR using the institution's ROR ID
       -> then try raw affiliation text

3. No institution exists
       -> use authorship.countries if present
       -> otherwise infer from raw_affiliation_strings

4. Raw affiliation inference
       -> country names
       -> country aliases
       -> US states / territories
       -> Indian states / union territories

The original JSONL is NEVER modified.

Output:
    input.jsonl
        ↓
    input_imputed.jsonl

Afterwards run your normal JSONL -> CSV -> DuckDB converter
against the *_imputed.jsonl file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

try:
    import pycountry
except ImportError:
    pycountry = None

try:
    import requests
except ImportError:
    requests = None

try:
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )
except ImportError:
    Progress = None


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_ENCODING = "utf-8"

# ROR endpoint.
ROR_BASE_URL = "https://api.ror.org/v2/organizations"

# Small delay between ROR requests.
# ROR is NOT queried for every record.
# It is only queried for institutions that have an ROR ID and
# are missing country information.
ROR_DELAY_SECONDS = 0.15

# Timeout for ROR requests.
ROR_TIMEOUT_SECONDS = 10

# ---------------------------------------------------------------------------
# Common country aliases
# ---------------------------------------------------------------------------

COUNTRY_ALIASES: dict[str, str] = {
    # United States
    "usa": "US",
    "u.s.a": "US",
    "u.s.a.": "US",
    "us": "US",
    "u.s": "US",
    "u.s.": "US",
    "united states": "US",
    "united states of america": "US",
    "america": "US",

    # United Kingdom
    "uk": "GB",
    "u.k": "GB",
    "u.k.": "GB",
    "united kingdom": "GB",
    "great britain": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",

    # India
    "india": "IN",
    "republic of india": "IN",

    # China
    "china": "CN",
    "people's republic of china": "CN",
    "peoples republic of china": "CN",
    "pr china": "CN",
    "p.r. china": "CN",

    # Japan
    "japan": "JP",

    # South Korea
    "south korea": "KR",
    "republic of korea": "KR",
    "korea, republic of": "KR",
    "korea": "KR",

    # North Korea
    "north korea": "KP",
    "democratic people's republic of korea": "KP",

    # Germany
    "germany": "DE",
    "federal republic of germany": "DE",

    # France
    "france": "FR",

    # Canada
    "canada": "CA",

    # Australia
    "australia": "AU",

    # New Zealand
    "new zealand": "NZ",

    # Singapore
    "singapore": "SG",

    # Malaysia
    "malaysia": "MY",

    # Indonesia
    "indonesia": "ID",

    # Pakistan
    "pakistan": "PK",

    # Bangladesh
    "bangladesh": "BD",

    # Nepal
    "nepal": "NP",

    # Sri Lanka
    "sri lanka": "LK",

    # Bhutan
    "bhutan": "BT",

    # Russia
    "russia": "RU",
    "russian federation": "RU",

    # Brazil
    "brazil": "BR",

    # Mexico
    "mexico": "MX",

    # Argentina
    "argentina": "AR",

    # Chile
    "chile": "CL",

    # Colombia
    "colombia": "CO",

    # Peru
    "peru": "PE",

    # South Africa
    "south africa": "ZA",

    # Egypt
    "egypt": "EG",

    # Nigeria
    "nigeria": "NG",

    # Kenya
    "kenya": "KE",

    # Ethiopia
    "ethiopia": "ET",

    # Ghana
    "ghana": "GH",

    # Saudi Arabia
    "saudi arabia": "SA",

    # United Arab Emirates
    "united arab emirates": "AE",
    "uae": "AE",

    # Israel
    "israel": "IL",

    # Iran
    "iran": "IR",
    "islamic republic of iran": "IR",

    # Iraq
    "iraq": "IQ",

    # Turkey
    "turkey": "TR",
    "türkiye": "TR",
    "turkiye": "TR",

    # Netherlands
    "netherlands": "NL",
    "the netherlands": "NL",
    "holland": "NL",

    # Belgium
    "belgium": "BE",

    # Switzerland
    "switzerland": "CH",

    # Austria
    "austria": "AT",

    # Sweden
    "sweden": "SE",

    # Norway
    "norway": "NO",

    # Denmark
    "denmark": "DK",

    # Finland
    "finland": "FI",

    # Poland
    "poland": "PL",

    # Czech Republic
    "czech republic": "CZ",
    "czechia": "CZ",

    # Portugal
    "portugal": "PT",

    # Spain
    "spain": "ES",

    # Italy
    "italy": "IT",

    # Greece
    "greece": "GR",

    # Ireland
    "ireland": "IE",

    # Ukraine
    "ukraine": "UA",

    # Vietnam
    "vietnam": "VN",
    "viet nam": "VN",

    # Thailand
    "thailand": "TH",

    # Philippines
    "philippines": "PH",

    # Taiwan
    "taiwan": "TW",

    # Hong Kong
    "hong kong": "HK",

    # Macao
    "macau": "MO",
    "macao": "MO",
}


# ============================================================================
# US STATES AND TERRITORIES
# ============================================================================

US_STATES: dict[str, str] = {
    "alabama": "US",
    "alaska": "US",
    "arizona": "US",
    "arkansas": "US",
    "california": "US",
    "colorado": "US",
    "connecticut": "US",
    "delaware": "US",
    "florida": "US",
    "georgia": "US",
    "hawaii": "US",
    "idaho": "US",
    "illinois": "US",
    "indiana": "US",
    "iowa": "US",
    "kansas": "US",
    "kentucky": "US",
    "louisiana": "US",
    "maine": "US",
    "maryland": "US",
    "massachusetts": "US",
    "michigan": "US",
    "minnesota": "US",
    "mississippi": "US",
    "missouri": "US",
    "montana": "US",
    "nebraska": "US",
    "nevada": "US",
    "new hampshire": "US",
    "new jersey": "US",
    "new mexico": "US",
    "new york": "US",
    "north carolina": "US",
    "north dakota": "US",
    "ohio": "US",
    "oklahoma": "US",
    "oregon": "US",
    "pennsylvania": "US",
    "rhode island": "US",
    "south carolina": "US",
    "south dakota": "US",
    "tennessee": "US",
    "texas": "US",
    "utah": "US",
    "vermont": "US",
    "virginia": "US",
    "washington": "US",
    "west virginia": "US",
    "wisconsin": "US",
    "wyoming": "US",

    # District
    "district of columbia": "US",
    "washington dc": "US",
    "washington d.c": "US",
    "washington d.c.": "US",

    # Territories
    "puerto rico": "US",
    "guam": "US",
    "american samoa": "US",
    "us virgin islands": "US",
    "u.s. virgin islands": "US",
    "northern mariana islands": "US",
}


# ============================================================================
# US STATE ABBREVIATIONS
# ============================================================================

US_STATE_ABBREVIATIONS: dict[str, str] = {
    "AL": "US",
    "AK": "US",
    "AZ": "US",
    "AR": "US",
    "CA": "US",
    "CO": "US",
    "CT": "US",
    "DE": "US",
    "FL": "US",
    "GA": "US",
    "HI": "US",
    "ID": "US",
    "IL": "US",
    "IN": "US",
    "IA": "US",
    "KS": "US",
    "KY": "US",
    "LA": "US",
    "ME": "US",
    "MD": "US",
    "MA": "US",
    "MI": "US",
    "MN": "US",
    "MS": "US",
    "MO": "US",
    "MT": "US",
    "NE": "US",
    "NV": "US",
    "NH": "US",
    "NJ": "US",
    "NM": "US",
    "NY": "US",
    "NC": "US",
    "ND": "US",
    "OH": "US",
    "OK": "US",
    "OR": "US",
    "PA": "US",
    "RI": "US",
    "SC": "US",
    "SD": "US",
    "TN": "US",
    "TX": "US",
    "UT": "US",
    "VT": "US",
    "VA": "US",
    "WA": "US",
    "WV": "US",
    "WI": "US",
    "WY": "US",
}


# ============================================================================
# INDIAN STATES AND UNION TERRITORIES
# ============================================================================

INDIAN_STATES: dict[str, str] = {
    "andhra pradesh": "IN",
    "arunachal pradesh": "IN",
    "assam": "IN",
    "bihar": "IN",
    "chhattisgarh": "IN",
    "goa": "IN",
    "gujarat": "IN",
    "haryana": "IN",
    "himachal pradesh": "IN",
    "jharkhand": "IN",
    "karnataka": "IN",
    "kerala": "IN",
    "madhya pradesh": "IN",
    "maharashtra": "IN",
    "manipur": "IN",
    "meghalaya": "IN",
    "mizoram": "IN",
    "nagaland": "IN",
    "odisha": "IN",
    "orissa": "IN",
    "punjab": "IN",
    "rajasthan": "IN",
    "sikkim": "IN",
    "tamil nadu": "IN",
    "tamilnadu": "IN",
    "telangana": "IN",
    "tripura": "IN",
    "uttar pradesh": "IN",
    "uttarakhand": "IN",
    "uttaranchal": "IN",
    "west bengal": "IN",
    "west bengal state": "IN",

    # Union Territories
    "andaman and nicobar islands": "IN",
    "andaman & nicobar islands": "IN",
    "chandigarh": "IN",
    "dadra and nagar haveli": "IN",
    "dadra and nagar haveli and daman and diu": "IN",
    "daman and diu": "IN",
    "delhi": "IN",
    "national capital territory of delhi": "IN",
    "jammu and kashmir": "IN",
    "jammu & kashmir": "IN",
    "ladakh": "IN",
    "lakshadweep": "IN",
    "puducherry": "IN",
    "pondicherry": "IN",
}


# ============================================================================
# NORMALIZATION
# ============================================================================

def normalize_text(value: Any) -> str:
    """Normalize arbitrary text for matching."""

    if value is None:
        return ""

    text = str(value).strip().lower()

    # Normalize Unicode-ish apostrophes.
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )

    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_country_code(value: Any) -> str | None:
    """
    Normalize a country code.

    Accept:
        IN
        in
        USA
        US
        GB
        etc.

    Return ISO-2 code or None.
    """

    if value is None:
        return None

    text = normalize_text(value)

    if not text:
        return None

    # Already ISO-2.
    if len(text) == 2 and text.isalpha():
        code = text.upper()

        if pycountry is not None:
            try:
                country = pycountry.countries.get(alpha_2=code)
                if country:
                    return code
            except Exception:
                pass

        # Explicit known codes.
        known_codes = {
            "US", "IN", "GB", "CN", "JP", "DE", "FR",
            "CA", "AU", "NZ", "SG", "MY", "ID", "PK",
            "BD", "NP", "LK", "KR", "KP", "RU", "BR",
            "MX", "ZA", "AE", "SA", "IL", "IR", "TR",
            "NL", "BE", "CH", "AT", "SE", "NO", "DK",
            "FI", "PL", "PT", "ES", "IT", "GR", "IE",
            "UA", "VN", "TH", "PH", "TW", "HK", "MO",
        }

        if code in known_codes:
            return code

    # ISO-3 code.
    if len(text) == 3 and text.isalpha() and pycountry is not None:
        try:
            country = pycountry.countries.get(alpha_3=text.upper())
            if country:
                return country.alpha_2
        except Exception:
            pass

    # Alias.
    if text in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[text]

    # pycountry name lookup.
    if pycountry is not None:
        try:
            country = pycountry.countries.lookup(text)
            if country:
                return country.alpha_2
        except Exception:
            pass

    return None


# ============================================================================
# COUNTRY MATCHING
# ============================================================================

def text_contains_phrase(text: str, phrase: str) -> bool:
    """
    Safe-ish whole phrase matching.

    Prevents 'india' from accidentally matching a larger word.
    """

    if not text or not phrase:
        return False

    pattern = rf"(?<![a-z]){re.escape(phrase)}(?![a-z])"

    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def infer_country_from_text(text: str) -> tuple[str | None, str | None]:
    """
    Infer a country from affiliation text.

    Returns:
        (country_code, method)

    Conservative ordering:

        1. Explicit country aliases
        2. Indian states
        3. US states
        4. US state abbreviations when clearly formatted
    """

    text_norm = normalize_text(text)

    if not text_norm:
        return None, None

    # ----------------------------------------------------------------------
    # 1. Explicit country names / aliases
    # ----------------------------------------------------------------------

    # Longest first to avoid partial conflicts.
    aliases = sorted(
        COUNTRY_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    for country_name, country_code in aliases:

        if text_contains_phrase(text_norm, country_name):
            return country_code, "affiliation-country-name"

    # ----------------------------------------------------------------------
    # 2. Indian states
    # ----------------------------------------------------------------------

    indian_states = sorted(
        INDIAN_STATES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    for state_name, country_code in indian_states:

        if text_contains_phrase(text_norm, state_name):
            return country_code, "affiliation-indian-state"

    # ----------------------------------------------------------------------
    # 3. US states
    # ----------------------------------------------------------------------

    us_states = sorted(
        US_STATES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    for state_name, country_code in us_states:

        if text_contains_phrase(text_norm, state_name):
            return country_code, "affiliation-us-state"

    # ----------------------------------------------------------------------
    # 4. US abbreviations
    #
    # Only match when abbreviation appears as a comma-delimited or
    # parenthesized token to reduce false positives.
    # ----------------------------------------------------------------------

    upper_text = str(text)

    for abbreviation, country_code in US_STATE_ABBREVIATIONS.items():

        pattern = (
            rf"(?:,\s*|\(\s*|\s)"
            rf"{re.escape(abbreviation)}"
            rf"(?:\s*,|\s*\)|\s|$)"
        )

        if re.search(pattern, upper_text):
            return country_code, "affiliation-us-state-abbreviation"

    return None, None


# ============================================================================
# AUTHORSHIP COUNTRY INFERENCE
# ============================================================================

def infer_from_authorship(
    authorship: dict[str, Any],
) -> tuple[str | None, str | None]:
    """
    Infer a country from an authorship.

    Priority:

        1. authorship.countries
        2. raw_affiliation_strings
    """

    # ----------------------------------------------------------------------
    # 1. Existing authorship countries
    # ----------------------------------------------------------------------

    countries = authorship.get("countries") or []

    if isinstance(countries, list):

        for value in countries:

            country = normalize_country_code(value)

            if country:
                return country, "authorship-countries"

    # ----------------------------------------------------------------------
    # 2. Raw affiliations
    # ----------------------------------------------------------------------

    raw_affiliations = authorship.get(
        "raw_affiliation_strings"
    ) or []

    if isinstance(raw_affiliations, list):

        for affiliation in raw_affiliations:

            if not affiliation:
                continue

            country, method = infer_country_from_text(
                str(affiliation)
            )

            if country:
                return country, method

    return None, None


# ============================================================================
# ROR CLIENT
# ============================================================================

class RORClient:
    """
    Small ROR API client.

    Only queries exact ROR organization IDs.

    We deliberately do NOT perform broad ROR name searches for every
    institution because that could result in a very large number of
    network requests and ambiguous matches.
    """

    def __init__(
        self,
        enabled: bool = False,
        delay: float = ROR_DELAY_SECONDS,
    ):
        self.enabled = enabled
        self.delay = delay

        self.cache: dict[str, str | None] = {}

        self.requests = 0
        self.successes = 0
        self.failures = 0

    @staticmethod
    def normalize_ror_id(value: Any) -> str | None:

        if not value:
            return None

        text = str(value).strip()

        if not text:
            return None

        # Example:
        # https://ror.org/xxxxxxxxx
        if "ror.org/" in text:
            text = text.rstrip("/").split("ror.org/")[-1]

        # Some datasets may store:
        # ror:xxxxxxxx
        if text.startswith("ror:"):
            text = text[4:]

        if not text:
            return None

        return text

    def get_country(
        self,
        ror_value: Any,
    ) -> str | None:

        if not self.enabled:
            return None

        if requests is None:
            return None

        ror_id = self.normalize_ror_id(ror_value)

        if not ror_id:
            return None

        if ror_id in self.cache:
            return self.cache[ror_id]

        url = f"{ROR_BASE_URL}/{ror_id}"

        try:

            self.requests += 1

            response = requests.get(
                url,
                timeout=ROR_TIMEOUT_SECONDS,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "OpenAlex-Country-Imputer/1.0",
                },
            )

            if response.status_code != 200:

                self.failures += 1

                self.cache[ror_id] = None

                return None

            data = response.json()

            # ROR v2 structure.
            locations = data.get("locations") or []

            for location in locations:

                if not isinstance(location, dict):
                    continue

                geonames_details = (
                    location.get("geonames_details")
                    or {}
                )

                country_code = normalize_country_code(
                    geonames_details.get("country_code")
                )

                if country_code:

                    self.successes += 1

                    self.cache[ror_id] = country_code

                    time.sleep(self.delay)

                    return country_code

                # Some responses may expose country directly.
                country = location.get("country") or {}

                if isinstance(country, dict):

                    country_code = normalize_country_code(
                        country.get("country_code")
                        or country.get("code")
                    )

                    if country_code:

                        self.successes += 1

                        self.cache[ror_id] = country_code

                        time.sleep(self.delay)

                        return country_code

            self.cache[ror_id] = None

            time.sleep(self.delay)

            return None

        except Exception:

            self.failures += 1

            self.cache[ror_id] = None

            return None


# ============================================================================
# STATISTICS
# ============================================================================

class Statistics:

    def __init__(self):

        self.records = 0

        self.authorships = 0

        self.institutions_seen = 0

        self.institutions_missing_country = 0

        self.institutions_imputed = 0

        self.institution_country_methods = Counter()

        self.authorships_without_institution = 0

        self.authorships_missing_country = 0

        self.authorships_imputed = 0

        self.authorship_country_methods = Counter()

        self.already_had_country = 0

        self.still_missing = 0

        self.json_errors = 0

        self.other_errors = 0

    def print_summary(
        self,
        elapsed_seconds: float,
    ):

        print()
        print("=" * 72)
        print("COUNTRY IMPUTATION SUMMARY")
        print("=" * 72)

        print(f"JSON records processed:             {self.records:,}")
        print(f"Authorships processed:              {self.authorships:,}")
        print()

        print("INSTITUTIONS")
        print("-" * 72)
        print(
            f"Institutions seen:                  "
            f"{self.institutions_seen:,}"
        )
        print(
            f"Institutions missing country:       "
            f"{self.institutions_missing_country:,}"
        )
        print(
            f"Institutions country imputed:       "
            f"{self.institutions_imputed:,}"
        )

        if self.institution_country_methods:

            for method, count in (
                self.institution_country_methods.most_common()
            ):
                print(
                    f"  {method:<36} {count:,}"
                )

        print()

        print("AUTHORSHIPS WITHOUT INSTITUTIONS")
        print("-" * 72)
        print(
            f"Without institutions:               "
            f"{self.authorships_without_institution:,}"
        )
        print(
            f"Missing country before inference:   "
            f"{self.authorships_missing_country:,}"
        )
        print(
            f"Country imputed:                    "
            f"{self.authorships_imputed:,}"
        )

        if self.authorship_country_methods:

            for method, count in (
                self.authorship_country_methods.most_common()
            ):
                print(
                    f"  {method:<36} {count:,}"
                )

        print()

        print("OVERALL")
        print("-" * 72)

        print(
            f"Already had country:                "
            f"{self.already_had_country:,}"
        )

        print(
            f"Still missing country:              "
            f"{self.still_missing:,}"
        )

        print(
            f"JSON decode errors:                 "
            f"{self.json_errors:,}"
        )

        print(
            f"Other errors:                       "
            f"{self.other_errors:,}"
        )

        print()

        print(
            f"Processing time:                    "
            f"{elapsed_seconds / 60:.2f} minutes"
        )

        print("=" * 72)


# ============================================================================
# MAIN IMPUTER
# ============================================================================

class JSONLCountryImputer:

    def __init__(
        self,
        input_path: str,
        output_path: str,
        use_ror: bool = False,
        test_limit: int | None = None,
    ):

        self.input_path = Path(input_path)

        self.output_path = Path(output_path)

        self.test_limit = test_limit

        self.ror = RORClient(
            enabled=use_ror
        )

        self.stats = Statistics()

    # ------------------------------------------------------------------------
    # Institution inference
    # ------------------------------------------------------------------------

    def infer_institution_country(
        self,
        institution: dict[str, Any],
        raw_affiliation: str | None,
    ) -> tuple[str | None, str | None]:

        # Existing country.
        existing = normalize_country_code(
            institution.get("country_code")
        )

        if existing:
            return existing, "existing"

        # ROR.
        ror_value = (
            institution.get("ror")
            or institution.get("ror_id")
        )

        if ror_value:

            country = self.ror.get_country(
                ror_value
            )

            if country:
                return country, "ror"

        # Affiliation.
        if raw_affiliation:

            country, method = infer_country_from_text(
                raw_affiliation
            )

            if country:
                return country, method

        # Institution name itself can sometimes contain country names.
        institution_name = institution.get(
            "display_name"
        )

        if institution_name:

            country, method = infer_country_from_text(
                str(institution_name)
            )

            if country:
                return country, (
                    "institution-name-" + method
                )

        return None, None

    # ------------------------------------------------------------------------
    # Process one authorship
    # ------------------------------------------------------------------------

    def process_authorship(
        self,
        authorship: dict[str, Any],
    ):

        self.stats.authorships += 1

        institutions = (
            authorship.get("institutions")
            or []
        )

        raw_affiliations = (
            authorship.get(
                "raw_affiliation_strings"
            )
            or []
        )

        # ====================================================================
        # CASE 1: HAS INSTITUTIONS
        # ====================================================================

        if institutions:

            for idx, institution in enumerate(
                institutions
            ):

                if not isinstance(
                    institution,
                    dict,
                ):
                    continue

                self.stats.institutions_seen += 1

                existing_country = normalize_country_code(
                    institution.get("country_code")
                )

                if existing_country:

                    # Normalize it in-place.
                    institution[
                        "country_code"
                    ] = existing_country

                    self.stats.already_had_country += 1

                    continue

                self.stats.institutions_missing_country += 1

                raw_affiliation = None

                if idx < len(raw_affiliations):

                    value = raw_affiliations[idx]

                    if value:

                        raw_affiliation = str(
                            value
                        ).strip()

                country, method = (
                    self.infer_institution_country(
                        institution,
                        raw_affiliation,
                    )
                )

                if country:

                    # IMPORTANT:
                    # Modify the original JSON object.
                    institution[
                        "country_code"
                    ] = country

                    self.stats.institutions_imputed += 1

                    if method:

                        self.stats.institution_country_methods[
                            method
                        ] += 1

                else:

                    # Make sure missing remains None/absent,
                    # but do not invent anything.
                    institution[
                        "country_code"
                    ] = None

            return

        # ====================================================================
        # CASE 2: NO INSTITUTIONS
        # ====================================================================

        self.stats.authorships_without_institution += 1

        countries = (
            authorship.get("countries")
            or []
        )

        existing_country = None

        if isinstance(countries, list):

            for value in countries:

                existing_country = (
                    normalize_country_code(value)
                )

                if existing_country:
                    break

        if existing_country:

            # Normalize to a clean list.
            authorship[
                "countries"
            ] = [existing_country]

            self.stats.already_had_country += 1

            return

        self.stats.authorships_missing_country += 1

        # Try raw affiliation strings.
        country = None
        method = None

        if isinstance(
            raw_affiliations,
            list,
        ):

            for affiliation in raw_affiliations:

                if not affiliation:
                    continue

                country, method = (
                    infer_country_from_text(
                        str(affiliation)
                    )
                )

                if country:
                    break

        if country:

            # THIS IS THE MOST IMPORTANT CHANGE.
            #
            # We write the inferred country back to
            # authorship.countries.
            #
            # Your existing JSONL -> CSV converter already reads
            # authorship.countries when no institution exists.
            authorship[
                "countries"
            ] = [country]

            self.stats.authorships_imputed += 1

            if method:

                self.stats.authorship_country_methods[
                    method
                ] += 1

        else:

            authorship[
                "countries"
            ] = []

            self.stats.still_missing += 1

    # ------------------------------------------------------------------------
    # Process one JSON record
    # ------------------------------------------------------------------------

    def process_record(
        self,
        record: dict[str, Any],
    ):

        authorships = (
            record.get("authorships")
            or []
        )

        if not isinstance(
            authorships,
            list,
        ):
            return

        for authorship in authorships:

            if not isinstance(
                authorship,
                dict,
            ):
                continue

            self.process_authorship(
                authorship
            )

    # ------------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------------

    def run(self):

        if not self.input_path.exists():

            raise FileNotFoundError(
                f"Input JSONL not found: "
                f"{self.input_path}"
            )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print("=" * 72)
        print("OPENALEX JSONL COUNTRY IMPUTATION")
        print("=" * 72)

        print(
            f"Input :  {self.input_path}"
        )

        print(
            f"Output:  {self.output_path}"
        )

        if self.test_limit is not None:

            print(
                f"Limit :  {self.test_limit:,} JSON records"
            )
        else:

            print(
                "Limit :  FULL DATASET"
            )

        print()

        start_time = time.time()

        if Progress is not None:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Imputing countries..."),
                BarColumn(),
                TextColumn("[green]{task.completed:,} records"),
                TextColumn("[yellow]• {task.fields[imputed]:,} imputed"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task(
                    "imputing",
                    total=self.test_limit,
                    imputed=0,
                )

                with open(
                    self.input_path,
                    "r",
                    encoding=DEFAULT_ENCODING,
                    buffering=1024 * 1024,
                ) as input_file, open(
                    self.output_path,
                    "w",
                    encoding=DEFAULT_ENCODING,
                    buffering=1024 * 1024,
                ) as output_file:

                    for line_number, line in enumerate(
                        input_file,
                        start=1,
                    ):

                        if (
                            self.test_limit is not None
                            and self.stats.records
                            >= self.test_limit
                        ):
                            break

                        line = line.strip()

                        if not line:
                            continue

                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as exc:
                            self.stats.json_errors += 1
                            progress.console.print(
                                f"\nWARNING: Invalid JSON at line {line_number}: {exc}"
                            )
                            output_file.write(line + "\n")
                            self.stats.records += 1
                            progress.advance(task)
                            continue

                        try:
                            self.process_record(record)
                            output_file.write(
                                json.dumps(
                                    record,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            self.stats.records += 1
                        except Exception as exc:
                            self.stats.other_errors += 1
                            progress.console.print(
                                f"\nWARNING: Error processing line {line_number}: {exc}"
                            )
                            output_file.write(
                                json.dumps(
                                    record,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            self.stats.records += 1

                        progress.update(
                            task,
                            advance=1,
                            imputed=self.stats.authorships_imputed
                            + self.stats.institutions_imputed,
                        )
        else:
            with open(
                self.input_path,
                "r",
                encoding=DEFAULT_ENCODING,
                buffering=1024 * 1024,
            ) as input_file, open(
                self.output_path,
                "w",
                encoding=DEFAULT_ENCODING,
                buffering=1024 * 1024,
            ) as output_file:

                for line_number, line in enumerate(
                    input_file,
                    start=1,
                ):

                    if (
                        self.test_limit is not None
                        and self.stats.records
                        >= self.test_limit
                    ):
                        break

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self.stats.json_errors += 1
                        print(
                            f"\nWARNING: Invalid JSON at line {line_number}: {exc}",
                            file=sys.stderr,
                        )
                        output_file.write(line + "\n")
                        self.stats.records += 1
                        continue

                    try:
                        self.process_record(record)
                        output_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        self.stats.records += 1
                    except Exception as exc:
                        self.stats.other_errors += 1
                        print(
                            f"\nWARNING: Error processing line {line_number}: {exc}",
                            file=sys.stderr,
                        )
                        output_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        self.stats.records += 1

        elapsed = time.time() - start_time

        self.stats.print_summary(
            elapsed
        )

        print()
        print(
            f"Imputed JSONL written to:"
        )
        print(
            f"  {self.output_path}"
        )

        print()

        if self.ror.enabled:

            print("ROR API")
            print("-" * 72)
            print(
                f"Requests:           "
                f"{self.ror.requests:,}"
            )
            print(
                f"Successful:         "
                f"{self.ror.successes:,}"
            )
            print(
                f"Failed:             "
                f"{self.ror.failures:,}"
            )

        print()


# ============================================================================
# DEFAULT OUTPUT NAME
# ============================================================================

def default_output_path(
    input_path: str,
) -> str:

    path = Path(input_path)

    return str(
        path.with_name(
            path.stem + "_imputed" + path.suffix
        )
    )


# ============================================================================
# INTERACTIVE MENU
# ============================================================================

def interactive_menu():

    
    input_path = input(
        "Path to original JSONL file: "
    ).strip()

    if not input_path:

        print("No input file provided.")
        return

    input_file = Path(input_path)

    if not input_file.exists():

        print()
        print(
            f"ERROR: File does not exist:\n"
            f"{input_file}"
        )

        return

    print()

    default_output = default_output_path(
        input_path
    )

    output_input = input(
        f"Output JSONL "
        f"[Enter = {default_output}]: "
    ).strip()

    output_path = (
        output_input
        if output_input
        else default_output
    )

    test_limit = None
    use_ror = True

    
    

    print()

    imputer = JSONLCountryImputer(
        input_path=str(
            input_file
        ),
        output_path=output_path,
        use_ror=use_ror,
        test_limit=test_limit,
    )

    try:

        imputer.run()

    except KeyboardInterrupt:

        print()
        print(
            "Interrupted by user."
        )

    except Exception as exc:

        print()
        print(
            f"ERROR: {exc}"
        )


# ============================================================================
# COMMAND LINE
# ============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Impute missing OpenAlex country information "
            "directly in JSONL before CSV/DuckDB conversion."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        help="Input OpenAlex JSONL file.",
    )

    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Output JSONL file. "
            "Default: <input>_imputed.jsonl"
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N JSON records. "
            "Useful for testing."
        ),
    )

    parser.add_argument(
        "--ror",
        action="store_true",
        help=(
            "Enable ROR API lookups for institutions "
            "with an ROR ID."
        ),
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive menu.",
    )

    return parser.parse_args()


# ============================================================================
# MAIN
# ============================================================================

def main():

    args = parse_args()

    # Interactive mode.
    if args.interactive or not args.input:

        interactive_menu()

        return

    input_path = args.input

    output_path = (
        args.output
        if args.output
        else default_output_path(
            input_path
        )
    )

    imputer = JSONLCountryImputer(
        input_path=input_path,
        output_path=output_path,
        use_ror=args.ror,
        test_limit=args.limit,
    )

    imputer.run()


if __name__ == "__main__":
    main()
"""Download, clean, validate, and prepare the Banking77 customer support dataset.

Source: PolyAI-LDN/task-specific-datasets (Banking77, ACL 2020)
Maps 77 fine-grained customer support intents into 6 realistic operational
departments with strict deduplication to prevent train/test text leakage.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import requests

from src.text_pipeline import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "support_tickets.csv"

TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)

DEPARTMENTS: tuple[str, ...] = (
    "Card Services",
    "Transfers & Deposits",
    "Disputes, Fees & Refunds",
    "Account & Security",
    "Cash & ATM",
    "Foreign Exchange",
)

INTENT_TO_DEPARTMENT: dict[str, str] = {
    # Card Services (23)
    "activate_my_card": "Card Services",
    "apple_pay_or_google_pay": "Card Services",
    "card_about_to_expire": "Card Services",
    "card_acceptance": "Card Services",
    "card_arrival": "Card Services",
    "card_delivery_estimate": "Card Services",
    "card_linking": "Card Services",
    "card_not_working": "Card Services",
    "change_pin": "Card Services",
    "compromised_card": "Card Services",
    "contactless_not_working": "Card Services",
    "declined_card_payment": "Card Services",
    "disposable_card_limits": "Card Services",
    "get_disposable_virtual_card": "Card Services",
    "get_physical_card": "Card Services",
    "getting_spare_card": "Card Services",
    "getting_virtual_card": "Card Services",
    "lost_or_stolen_card": "Card Services",
    "order_physical_card": "Card Services",
    "pending_card_payment": "Card Services",
    "pin_blocked": "Card Services",
    "virtual_card_not_working": "Card Services",
    "visa_or_mastercard": "Card Services",
    # Transfers & Deposits (19)
    "automatic_top_up": "Transfers & Deposits",
    "balance_not_updated_after_bank_transfer": "Transfers & Deposits",
    "balance_not_updated_after_cheque_or_cash_deposit": "Transfers & Deposits",
    "beneficiary_not_allowed": "Transfers & Deposits",
    "cancel_transfer": "Transfers & Deposits",
    "declined_transfer": "Transfers & Deposits",
    "failed_transfer": "Transfers & Deposits",
    "pending_top_up": "Transfers & Deposits",
    "pending_transfer": "Transfers & Deposits",
    "receiving_money": "Transfers & Deposits",
    "top_up_by_cash_or_cheque": "Transfers & Deposits",
    "top_up_failed": "Transfers & Deposits",
    "top_up_limits": "Transfers & Deposits",
    "top_up_reverted": "Transfers & Deposits",
    "topping_up_by_card": "Transfers & Deposits",
    "transfer_into_account": "Transfers & Deposits",
    "transfer_not_received_by_recipient": "Transfers & Deposits",
    "transfer_timing": "Transfers & Deposits",
    "verify_top_up": "Transfers & Deposits",
    # Disputes, Fees & Refunds (12)
    "refund_not_showing_up": "Disputes, Fees & Refunds",
    "card_payment_fee_charged": "Disputes, Fees & Refunds",
    "card_payment_not_recognised": "Disputes, Fees & Refunds",
    "cash_withdrawal_not_recognised": "Disputes, Fees & Refunds",
    "direct_debit_payment_not_recognised": "Disputes, Fees & Refunds",
    "extra_charge_on_statement": "Disputes, Fees & Refunds",
    "request_refund": "Disputes, Fees & Refunds",
    "reverted_card_payment": "Disputes, Fees & Refunds",
    "top_up_by_bank_transfer_charge": "Disputes, Fees & Refunds",
    "top_up_by_card_charge": "Disputes, Fees & Refunds",
    "transaction_charged_twice": "Disputes, Fees & Refunds",
    "transfer_fee_charged": "Disputes, Fees & Refunds",
    # Account & Security (10)
    "age_limit": "Account & Security",
    "country_support": "Account & Security",
    "edit_personal_details": "Account & Security",
    "lost_or_stolen_phone": "Account & Security",
    "passcode_forgotten": "Account & Security",
    "terminate_account": "Account & Security",
    "unable_to_verify_identity": "Account & Security",
    "verify_my_identity": "Account & Security",
    "verify_source_of_funds": "Account & Security",
    "why_verify_identity": "Account & Security",
    # Cash & ATM (6)
    "atm_support": "Cash & ATM",
    "card_swallowed": "Cash & ATM",
    "cash_withdrawal_charge": "Cash & ATM",
    "declined_cash_withdrawal": "Cash & ATM",
    "pending_cash_withdrawal": "Cash & ATM",
    "wrong_amount_of_cash_received": "Cash & ATM",
    # Foreign Exchange (7)
    "card_payment_wrong_exchange_rate": "Foreign Exchange",
    "exchange_charge": "Foreign Exchange",
    "exchange_rate": "Foreign Exchange",
    "exchange_via_app": "Foreign Exchange",
    "fiat_currency_support": "Foreign Exchange",
    "supported_cards_and_currencies": "Foreign Exchange",
    "wrong_exchange_rate_for_cash_withdrawal": "Foreign Exchange",
}

EXPECTED_COLUMNS: list[str] = [
    "doc_id",
    "text",
    "department",
    "intent",
    "topic",
    "word_count",
]


def _normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace/newlines and trim outer spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _normalize_intent(intent: str) -> str:
    """Normalize raw intent labels to lowercase snake_case without trailing '?'."""
    return intent.strip().lower().rstrip("?")


def _dedup_key(text: str) -> str:
    """Canonical post-cleaning key so contraction/spelling twins deduplicate cleanly."""
    return clean_text(text)


def _intent_to_topic(intent: str) -> str:
    """Convert normalized snake_case intent into a clean Title Case topic label."""
    minor = {"of", "or", "by", "on", "to", "my", "via", "after", "for"}
    words = intent.split("_")
    formatted: list[str] = []
    for idx, word in enumerate(words):
        if word == "pin":
            formatted.append("PIN")
        elif word == "atm":
            formatted.append("ATM")
        elif idx > 0 and word in minor:
            formatted.append(word)
        else:
            formatted.append(word.capitalize())
    return " ".join(formatted)


def _download_csv(url: str, split_name: str, timeout: int = 30) -> pd.DataFrame:
    """Download a single Banking77 CSV split from GitHub."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    required = {"text", "category"}
    if not required.issubset(df.columns):
        raise ValueError(f"Expected columns {required} in {split_name} CSV, got {set(df.columns)}")
    df = df.loc[:, ["text", "category"]].copy()
    df["source_split"] = split_name
    return df


def download_and_prepare_dataset(force: bool = False) -> pd.DataFrame:
    """Download, clean, map, deduplicate, and persist the support tickets CSV."""
    if DATA_PATH.exists() and not force:
        return load_tickets(DATA_PATH)

    raw_train = _download_csv(TRAIN_URL, "train")
    raw_test = _download_csv(TEST_URL, "test")
    raw_df = pd.concat([raw_train, raw_test], ignore_index=True)
    raw_count = len(raw_df)

    # Drop nulls and clean text whitespace
    cleaned = raw_df.dropna(subset=["text", "category"]).copy()
    null_dropped = raw_count - len(cleaned)
    cleaned["text"] = cleaned["text"].astype(str).map(_normalize_whitespace)
    cleaned["intent"] = cleaned["category"].astype(str).map(_normalize_intent)

    # Drop empty or too-short tickets (< 3 words)
    cleaned["word_count"] = cleaned["text"].str.split().str.len()
    before_short = len(cleaned)
    cleaned = cleaned.loc[cleaned["word_count"] >= 3].copy()
    short_dropped = before_short - len(cleaned)

    # Verify every single intent maps to a known department
    unmapped = sorted(set(cleaned["intent"].unique()) - set(INTENT_TO_DEPARTMENT.keys()))
    if unmapped:
        raise ValueError(f"Unmapped intents found in dataset: {unmapped}")

    cleaned["department"] = cleaned["intent"].map(INTENT_TO_DEPARTMENT)
    cleaned["topic"] = cleaned["intent"].map(_intent_to_topic)

    # Deduplicate using canonical post-cleaning text key (prevents contraction twins leaking)
    cleaned["_key"] = cleaned["text"].map(_dedup_key)
    cleaned = cleaned.loc[cleaned["_key"].str.len() > 0].copy()
    before_dedup = len(cleaned)
    cross_split_dups = int(
        cleaned.groupby("_key")["source_split"].nunique().gt(1).sum()
    )
    cleaned = cleaned.drop_duplicates(subset=["_key"], keep="first").copy()
    dedup_dropped = before_dedup - len(cleaned)

    # Assign stable sequential ticket IDs and select final schema
    cleaned = cleaned.reset_index(drop=True)
    cleaned["doc_id"] = [f"TKT-{i:05d}" for i in range(1, len(cleaned) + 1)]
    cleaned["word_count"] = cleaned["word_count"].astype(int)
    final_df = cleaned.loc[:, EXPECTED_COLUMNS].copy()

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(DATA_PATH, index=False, encoding="utf-8")

    # Print transparent data-quality audit summary
    print("=" * 64)
    print("BANKING77 SUPPORT TICKETS — DATA PREPARATION AUDIT")
    print("=" * 64)
    print(f"Raw downloaded rows:        {raw_count:,} (train={len(raw_train):,}, test={len(raw_test):,})")
    print(f"Dropped null rows:          {null_dropped:,}")
    print(f"Dropped short (<3 words):   {short_dropped:,}")
    print(f"Cross-split dup keys found: {cross_split_dups:,}")
    print(f"Dropped duplicate rows:     {dedup_dropped:,}")
    print(f"Final clean unique tickets: {len(final_df):,}")
    print(f"Unique intents mapped:      {final_df['intent'].nunique()} / {len(INTENT_TO_DEPARTMENT)}")
    print(f"Unique departments:         {final_df['department'].nunique()}")
    print(f"Word count (min/med/avg/max): "
          f"{final_df['word_count'].min()} / "
          f"{final_df['word_count'].median():.0f} / "
          f"{final_df['word_count'].mean():.1f} / "
          f"{final_df['word_count'].max()}")
    print(f"Null cells in final CSV:    {int(final_df.isna().sum().sum())}")
    print(f"Saved to:                   {DATA_PATH}")
    print("-" * 64)
    print("Department Distribution:")
    counts = final_df["department"].value_counts()
    for dept, count in counts.items():
        pct = 100.0 * count / len(final_df)
        print(f"  {dept:<26} {count:>5,} ({pct:5.1f}%)")
    print("=" * 64)

    return final_df


def load_tickets(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned support tickets dataset from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python -m src.data_loader` first."
        )
    df = pd.read_csv(path, encoding="utf-8")
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing_cols}")
    return df


if __name__ == "__main__":
    download_and_prepare_dataset(force=True)

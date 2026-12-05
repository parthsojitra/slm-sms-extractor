"""Indian SMS synthetic data generator for fine-tuning SLM models.

Generates realistic, varied Indian banking, UPI, OTP, bill, informational, and spam/promo
SMS messages paired with structured JSON extraction labels following Hugging Face chat format.
Supports configurable class distributions and template-disjoint validation/test splits.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from slm_sms.core.logging import get_logger
from slm_sms.data.schema import SMSChatMessage, SMSChatSample, SMSEntity

logger = get_logger(__name__)


class IndianSMSGenerator:
    """Configurable synthetic data generator for production-style Indian SMS messages."""

    SYSTEM_PROMPT = "Extract structured JSON from SMS. Output valid JSON only."

    DEFAULT_DISTRIBUTION: dict[str, float] = {
        "debit_ratio": 0.42,
        "credit_refund_ratio": 0.18,
        "otp_ratio": 0.13,
        "bill_ratio": 0.08,
        "info_ratio": 0.11,
        "spam_promo_ratio": 0.08,
    }

    BANKS = [
        {"name": "HDFC Bank", "code": "HDFCBK", "headers": ["VM-HDFCBK", "AD-HDFCBK", "QP-HDFCBK"]},
        {
            "name": "ICICI Bank",
            "code": "ICICIB",
            "headers": ["AD-ICICIB", "VM-ICICIB", "BZ-ICICIB"],
        },
        {
            "name": "State Bank of India",
            "code": "SBIINB",
            "headers": ["BZ-SBIINB", "MD-SBIINB", "AD-SBISMS"],
        },
        {"name": "Axis Bank", "code": "AXISBK", "headers": ["AX-AXISBK", "AD-AXISBK", "VK-AXISBK"]},
        {
            "name": "Kotak Mahindra Bank",
            "code": "KOTAKB",
            "headers": ["VK-KOTAKB", "AD-KOTAKB", "QP-KOTAKB"],
        },
        {"name": "Punjab National Bank", "code": "PNBSMS", "headers": ["AD-PNBSMS", "BZ-PNBSMS"]},
        {"name": "Bank of Baroda", "code": "BOBTXN", "headers": ["AD-BOBTXN", "VM-BOBTXN"]},
        {"name": "IndusInd Bank", "code": "INDBNK", "headers": ["CP-INDBNK", "AD-INDBNK"]},
        {"name": "Yes Bank", "code": "YESBNK", "headers": ["JM-YESBNK", "AD-YESBNK"]},
        {"name": "Federal Bank", "code": "FEDBNK", "headers": ["MD-FEDBNK", "AD-FEDBNK"]},
    ]

    UPI_APPS = ["Google Pay", "PhonePe", "Paytm", "BHIM", "CRED", "Amazon Pay", "Navi UPI"]

    MERCHANTS = [
        # Food & Groceries
        {"name": "Swiggy", "vpa": "swiggy@axisbank", "category": "food_dining"},
        {"name": "Zomato", "vpa": "zomato@hdfcbank", "category": "food_dining"},
        {"name": "Blinkit", "vpa": "blinkit@icici", "category": "shopping"},
        {"name": "Zepto", "vpa": "zepto@axisbank", "category": "shopping"},
        {"name": "Instamart", "vpa": "swiggyinstamart@icici", "category": "shopping"},
        {"name": "BigBasket", "vpa": "bigbasket@hdfcbank", "category": "shopping"},
        {"name": "McDonald's", "vpa": "mcdonalds@kotak", "category": "food_dining"},
        {"name": "Domino's Pizza", "vpa": "dominos@icici", "category": "food_dining"},
        {"name": "Starbucks India", "vpa": "starbucks@okhdfcbank", "category": "food_dining"},
        # E-commerce & Retail
        {"name": "Amazon India", "vpa": "amazonpay@apl", "category": "shopping"},
        {"name": "Flipkart", "vpa": "flipkart@axisbank", "category": "shopping"},
        {"name": "Myntra", "vpa": "myntra@icici", "category": "shopping"},
        {"name": "Nykaa", "vpa": "nykaa@kotak", "category": "shopping"},
        {"name": "Ajio", "vpa": "ajio@hdfcbank", "category": "shopping"},
        {"name": "DMART", "vpa": "dmartretail@icici", "category": "shopping"},
        {"name": "Reliance Digital", "vpa": "reliancedigital@hdfcbank", "category": "shopping"},
        {"name": "Croma", "vpa": "croma@tatapay", "category": "shopping"},
        # Travel & Mobility
        {"name": "Uber India", "vpa": "uber.india@icici", "category": "travel"},
        {"name": "Ola Cabs", "vpa": "ola@axisbank", "category": "travel"},
        {"name": "IRCTC", "vpa": "irctc@sbi", "category": "travel"},
        {"name": "MakeMyTrip", "vpa": "makemytrip@hdfcbank", "category": "travel"},
        {"name": "IndiGo", "vpa": "indigo@icici", "category": "travel"},
        {"name": "Rapido", "vpa": "rapido@paytm", "category": "travel"},
        # Health & Pharmacy
        {"name": "Apollo Pharmacy", "vpa": "apollopharmacy@hdfcbank", "category": "health"},
        {"name": "Tata 1mg", "vpa": "tata1mg@icici", "category": "health"},
        {"name": "PharmEasy", "vpa": "pharmeasy@axisbank", "category": "health"},
        # Entertainment & Utilities
        {"name": "BookMyShow", "vpa": "bookmyshow@kotak", "category": "entertainment"},
        {"name": "Netflix India", "vpa": "netflix@icici", "category": "entertainment"},
        {"name": "Airtel Payments", "vpa": "airtelbill@airtel", "category": "utilities"},
        {"name": "Jio Infocomm", "vpa": "jio@jioaxis", "category": "utilities"},
        {"name": "Tata Power", "vpa": "tatapower@icici", "category": "utilities"},
        {"name": "BESCOM", "vpa": "bescom@sbi", "category": "utilities"},
        {"name": "Adani Electricity", "vpa": "adani.elec@axisbank", "category": "utilities"},
    ]

    P2P_CONTACTS = [
        {"name": "Rahul Sharma", "vpa": "rahul.sharma@oksbi"},
        {"name": "Priya Nair", "vpa": "priyanair@okicici"},
        {"name": "Amit Patel", "vpa": "amitp92@ybl"},
        {"name": "Neha Gupta", "vpa": "neha.g@okhdfcbank"},
        {"name": "Vikram Mehta", "vpa": "vikram.m@paytm"},
        {"name": "Ananya Iyer", "vpa": "ananya@axl"},
    ]

    WALLETS = ["Paytm Wallet", "Amazon Pay Balance", "NHAI FASTag", "PhonePe Wallet"]
    FX_CURRENCIES = ["USD", "EUR", "GBP", "AED", "SGD"]
    FX_MERCHANTS = ["OPENAI", "APPLE.COM/BILL", "AWS EMEA", "GITHUB.COM", "SPOTIFY"]
    SAFETY_FOOTERS = [
        "",
        "",
        " Not you? Call 18002586161.",
        " Report unauthorized txn via SMS BLOCK to 5676712.",
        "\nTo dispute, visit bank portal.",
    ]
    CURRENCY_SYMBOLS = ["Rs.", "Rs ", "INR ", "₹", "Rs. "]

    def __init__(
        self,
        seed: int | None = 42,
        distribution: dict[str, float] | None = None,
    ):
        self.rng = random.Random(seed)
        raw_dist = dict(self.DEFAULT_DISTRIBUTION)
        if distribution:
            for key, val in distribution.items():
                if key in raw_dist:
                    raw_dist[key] = float(val)
        total = sum(raw_dist.values())
        if total <= 0:
            raise ValueError("Generation distribution weights must sum to a positive number.")
        self.distribution = {k: v / total for k, v in raw_dist.items()}

    def _rand_amount(self, min_amt: float = 20.0, max_amt: float = 85000.0) -> float:
        amt = round(self.rng.uniform(min_amt, max_amt), 2)
        if amt > 100 and self.rng.random() < 0.45:
            amt = float(round(amt))
        return amt

    def _format_indian(self, amt: float) -> str:
        """Format a number using the Indian numbering system (lakh/crore grouping)."""
        int_part, dec_part = f"{amt:.2f}".split(".")
        if len(int_part) <= 3:
            return f"{int_part}.{dec_part}"
        result = int_part[-3:]
        int_part = int_part[:-3]
        while len(int_part) > 2:
            result = int_part[-2:] + "," + result
            int_part = int_part[:-2]
        if int_part:
            result = int_part + "," + result
        return f"{result}.{dec_part}"

    def _format_amt(
        self,
        amt: float,
        curr_sym: str,
        allow_terse: bool = False,
    ) -> str:
        """Format an amount with Indian grouping and occasional whole-rupee shorthand."""
        formatted = self._format_indian(amt)
        if allow_terse and amt.is_integer() and self.rng.random() < 0.35:
            int_only = formatted.split(".")[0]
            if self.rng.random() < 0.4:
                return f"{curr_sym}{int_only}/-"
            return f"{curr_sym}{int_only}"
        return f"{curr_sym}{formatted}"

    def _rand_header(self, bank: dict[str, Any]) -> str:
        header = self.rng.choice(bank["headers"])
        if self.rng.random() < 0.35:
            return f"{header}-{self.rng.choice(['S', 'T'])}"
        return header

    def _rand_footer(self) -> str:
        return self.rng.choice(self.SAFETY_FOOTERS)

    def _rand_account(self) -> str:
        return f"{self.rng.randint(1000, 9999)}"

    def _rand_ref(self) -> str:
        return f"{self.rng.randint(400000000000, 499999999999)}"

    def _rand_date_time(self) -> tuple[str, str]:
        days_ago = self.rng.randint(0, 45)
        dt = datetime.now() - timedelta(days=days_ago, minutes=self.rng.randint(5, 720))
        date_formats = [
            dt.strftime("%d-%m-%y"),
            dt.strftime("%d-%m-%Y"),
            dt.strftime("%d-%b-%y"),
            dt.strftime("%d-%b-%Y"),
            dt.strftime("%d/%m/%y"),
            dt.strftime("%d/%m/%Y"),
        ]
        time_formats = [
            dt.strftime("%H:%M:%S"),
            dt.strftime("%H:%M"),
            dt.strftime("%I:%M %p"),
        ]
        return self.rng.choice(date_formats), self.rng.choice(time_formats)

    def _rand_otp(self) -> str:
        if self.rng.random() < 0.25:
            return f"{self.rng.randint(1000, 9999)}"
        return f"{self.rng.randint(100000, 999999)}"

    def _choose_template(self, templates: list[Any], split_role: str = "all") -> Any:
        """Select a template respecting train vs eval template holdout when requested."""
        if split_role not in ("train", "eval") or len(templates) < 2:
            return self.rng.choice(templates)
        eval_count = max(1, len(templates) // 4)
        split_idx = len(templates) - eval_count
        pool = templates[:split_idx] if split_role == "train" else templates[split_idx:]
        return self.rng.choice(pool)

    # ---------------- Generator Methods ---------------- #

    def generate_debit_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        bank = self.rng.choice(self.BANKS)
        header = self._rand_header(bank)
        merchant = self.rng.choice(self.MERCHANTS)
        p2p = self.rng.choice(self.P2P_CONTACTS)
        wallet = self.rng.choice(self.WALLETS)
        account = self._rand_account()
        amount = self._rand_amount(45.0, 35000.0)
        curr_sym = self.rng.choice(self.CURRENCY_SYMBOLS)
        formatted_amount = self._format_amt(amount, curr_sym, allow_terse=True)
        bal_amount = round(self.rng.uniform(500.0, 150000.0), 2)
        formatted_bal = self._format_amt(bal_amount, curr_sym)
        date_str, time_str = self._rand_date_time()
        ref_id = self._rand_ref()
        use_vpa = self.rng.random() < 0.60
        merchant_str = merchant["vpa"] if use_vpa else merchant["name"]
        upi_app = self.rng.choice(self.UPI_APPS)
        footer = self._rand_footer()

        fx_curr = self.rng.choice(self.FX_CURRENCIES)
        fx_amt = round(self.rng.uniform(5.0, 400.0), 2)
        fx_merch = self.rng.choice(self.FX_MERCHANTS)
        p2p_label = p2p["vpa"] if self.rng.random() < 0.5 else p2p["name"]

        # tuple layout: (text, amount, curr, merch, acc, bal, ref, dt, cat)
        templates = [
            # --- Train pool ---
            (
                f"[{header}] {formatted_amount} debited from A/c **{account} on {date_str} to {merchant_str} (UPI Ref: {ref_id}). Avl Bal: {formatted_bal}.{footer}",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                ref_id,
                date_str,
                merchant["category"],
            ),
            (
                f"Dear Customer, {formatted_amount} has been debited from your {bank['name']} A/c ending {account} towards {merchant_str} on {date_str} {time_str}. UPI Ref no {ref_id}. Avl Bal: {formatted_bal}.",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                ref_id,
                f"{date_str} {time_str}",
                merchant["category"],
            ),
            (
                f"Alert: {formatted_amount} spent on your {bank['name']} Card ending XX{account} at {merchant_str} on {date_str} at {time_str}. Avl Limit: {formatted_bal}.{footer}",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                None,
                f"{date_str} {time_str}",
                merchant["category"],
            ),
            (
                f"A/c *{account} debited for {formatted_amount} on {date_str} {time_str} via UPI to {merchant_str}. UTR: {ref_id}. Bal: {formatted_bal} - {bank['name']}",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                ref_id,
                f"{date_str} {time_str}",
                merchant["category"],
            ),
            (
                f"Paid {formatted_amount} to {merchant_str} via {upi_app} UPI Ref {ref_id} from {bank['name']} A/c ...{account}. Avl Bal: {formatted_bal}",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                ref_id,
                None,
                merchant["category"],
            ),
            (
                f"[{header}] A/c {account} debited by {formatted_amount} on {date_str}. Info: UPI/{ref_id}/{merchant_str}. Total Bal: {formatted_bal}.",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                ref_id,
                date_str,
                merchant["category"],
            ),
            (
                f"Txn Alert: {formatted_amount} debited from your A/c {account} on {date_str} to VPA {merchant_str}. Ref: {ref_id}. Check balance on {bank['name']} App.",
                amount,
                "INR",
                merchant_str,
                account,
                None,
                ref_id,
                date_str,
                merchant["category"],
            ),
            (
                f"{header}: Paid {formatted_amount} to {p2p_label} from Ac x{account} via {upi_app}.\nUPI Ref: {ref_id}. Bal: {formatted_bal}.",
                amount,
                "INR",
                p2p_label,
                account,
                bal_amount,
                ref_id,
                None,
                "banking",
            ),
            (
                f"ATM WDL Alert: {formatted_amount} withdrawn at {bank['name']} ATM using Card ending {account} on {date_str} {time_str}. Avl Bal: {formatted_bal}.",
                amount,
                "INR",
                bank["name"],
                account,
                bal_amount,
                None,
                f"{date_str} {time_str}",
                "banking",
            ),
            (
                f"International Txn: {fx_curr} {fx_amt:.2f} charged on {bank['name']} Card XX{account} at {fx_merch} on {date_str}.{footer}",
                fx_amt,
                fx_curr,
                fx_merch,
                account,
                None,
                None,
                date_str,
                "shopping",
            ),
            # --- Eval holdout pool (unseen phrasing & formatting) ---
            (
                f"{bank['name']} Txn\nAmt: {formatted_amount}\nAc: XXXX{account}\nTo: {merchant_str}\nRef: {ref_id}\nDate: {date_str}",
                amount,
                "INR",
                merchant_str,
                account,
                None,
                ref_id,
                date_str,
                merchant["category"],
            ),
            (
                f"ECom POS Alert! Your Card x{account} was charged {formatted_amount} at {merchant_str} on {date_str}. Avl Bal {formatted_bal}.{footer}",
                amount,
                "INR",
                merchant_str,
                account,
                bal_amount,
                None,
                date_str,
                merchant["category"],
            ),
            (
                f"Money Transfer: {formatted_amount} debited from {bank['name']} Ac ending with {account} to {wallet}. IMPS Ref {ref_id}. Bal: {formatted_bal}.",
                amount,
                "INR",
                wallet,
                account,
                bal_amount,
                ref_id,
                None,
                "banking",
            ),
            (
                f"NACH/EMI Debit: {formatted_amount} debited from A/c **{account} towards {bank['name']} EMI on {date_str} (Ref: {ref_id}).",
                amount,
                "INR",
                bank["name"],
                account,
                None,
                ref_id,
                date_str,
                "banking",
            ),
        ]

        text, ent_amt, ent_curr, ent_merch, ent_acc, ent_bal, ent_ref, ent_dt, ent_cat = (
            self._choose_template(templates, split_role)
        )
        return text, SMSEntity(
            type="debit",
            amount=ent_amt,
            currency=ent_curr,
            merchant=ent_merch,
            account=ent_acc,
            balance=ent_bal,
            reference_id=ent_ref,
            date_time=ent_dt,
            category=ent_cat,
            spam=False,
        )

    def generate_credit_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        bank = self.rng.choice(self.BANKS)
        header = self._rand_header(bank)
        merchant = self.rng.choice(self.MERCHANTS)
        p2p = self.rng.choice(self.P2P_CONTACTS)
        account = self._rand_account()
        amount = self._rand_amount(100.0, 120000.0)
        curr_sym = self.rng.choice(self.CURRENCY_SYMBOLS)
        formatted_amount = self._format_amt(amount, curr_sym, allow_terse=True)
        bal_amount = round(self.rng.uniform(5000.0, 250000.0), 2)
        formatted_bal = self._format_amt(bal_amount, curr_sym)
        date_str, time_str = self._rand_date_time()
        ref_id = self._rand_ref()
        upi_app = self.rng.choice(self.UPI_APPS)

        credit_types = ["salary", "refund", "upi_credit", "cashback"]
        c_type = self.rng.choice(credit_types)

        if c_type == "salary":
            company = self.rng.choice(
                [
                    "INFOSYS LTD",
                    "TCS CORP",
                    "WIPRO TECH",
                    "GOOGLE INDIA",
                    "ACCENTURE",
                    "TECH MAHINDRA",
                ]
            )
            salary_templates = [
                f"[{header}] A/c *{account} credited by {formatted_amount} on {date_str} by Salary transfer from {company}. Avl Bal: {formatted_bal}.",
                f"Salary Alert! {formatted_amount} deposited into your {bank['name']} A/c XX{account} from {company} on {date_str}. Total Bal: {formatted_bal}.",
                f"NEFT Credit: Your {bank['name']} Ac ending {account} received {formatted_amount} from {company} on {date_str}. Bal: {formatted_bal}.",
                f"{header}: Ac {account} Cr with {formatted_amount} on {date_str} Info: SAL/{company}. Avl Bal {formatted_bal}.",
            ]
            text = self._choose_template(salary_templates, split_role)
            entity = SMSEntity(
                type="credit",
                amount=amount,
                currency="INR",
                merchant=company,
                account=account,
                balance=bal_amount,
                reference_id=None,
                date_time=date_str,
                category="banking",
                spam=False,
            )
        elif c_type == "refund":
            refund_templates = [
                (
                    f"Refund of {formatted_amount} processed for your order #{ref_id[:8]} from {merchant['name']} to your Card ending {account}. Expected within 2-4 days.",
                    ref_id[:8],
                    None,
                ),
                (
                    f"[{header}] Refund Credit: {formatted_amount} credited to {bank['name']} A/c *{account} from {merchant['name']} (Ref: {ref_id}).",
                    ref_id,
                    None,
                ),
                (
                    f"Reversal Alert: {formatted_amount} from {merchant['name']} reversed to Card XX{account} on {date_str}. Ref {ref_id[:8]}.",
                    ref_id[:8],
                    date_str,
                ),
            ]
            text, ent_ref, ent_dt = self._choose_template(refund_templates, split_role)
            entity = SMSEntity(
                type="refund",
                amount=amount,
                currency="INR",
                merchant=merchant["name"],
                account=account,
                balance=None,
                reference_id=ent_ref,
                date_time=ent_dt,
                category=merchant["category"],
                spam=False,
            )
        elif c_type == "cashback":
            cb_templates = [
                f"Cashback Alert! {formatted_amount} credited to your A/c {account} from {upi_app} for UPI txn {ref_id}. Net Bal: {formatted_bal}.",
                f"Rewards: {formatted_amount} cashback from {upi_app} added to {bank['name']} Ac *{account} (Ref {ref_id}). Avl Bal: {formatted_bal}.",
                f"{upi_app} Cashback of {formatted_amount} received in A/c ending {account}. UTR {ref_id}. Bal: {formatted_bal}.",
            ]
            text = self._choose_template(cb_templates, split_role)
            entity = SMSEntity(
                type="credit",
                amount=amount,
                currency="INR",
                merchant=upi_app,
                account=account,
                balance=bal_amount,
                reference_id=ref_id,
                date_time=None,
                category="banking",
                spam=False,
            )
        else:
            p2p_label = p2p["vpa"] if self.rng.random() < 0.5 else p2p["name"]
            upi_templates = [
                (
                    f"Dear Customer, {formatted_amount} credited to your {bank['name']} A/c XX{account} on {date_str} through UPI from {merchant['vpa']} (Ref {ref_id}). Avl Bal: {formatted_bal}.",
                    merchant["vpa"],
                    date_str,
                    merchant["category"],
                ),
                (
                    f"[{header}] Received {formatted_amount} in Ac *{account} from {p2p_label} via {upi_app} on {date_str} {time_str}. Ref:{ref_id}. Bal:{formatted_bal}",
                    p2p_label,
                    f"{date_str} {time_str}",
                    "banking",
                ),
                (
                    f"IMPS Credit: {formatted_amount} received from {p2p['name']} into {bank['name']} Ac ending with {account}. UTR {ref_id}. Avl Bal: {formatted_bal}.",
                    p2p["name"],
                    None,
                    "banking",
                ),
                (
                    f"Money Received!\n{formatted_amount} credited to A/c x{account} from {p2p_label} on {date_str}.\nRef No: {ref_id}\nAvl Bal: {formatted_bal}",
                    p2p_label,
                    date_str,
                    "banking",
                ),
            ]
            text, ent_merch, ent_dt, ent_cat = self._choose_template(upi_templates, split_role)
            entity = SMSEntity(
                type="credit",
                amount=amount,
                currency="INR",
                merchant=ent_merch,
                account=account,
                balance=bal_amount,
                reference_id=ref_id,
                date_time=ent_dt,
                category=ent_cat,
                spam=False,
            )

        return text, entity

    def generate_otp_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        bank = self.rng.choice(self.BANKS)
        header = self._rand_header(bank)
        merchant = self.rng.choice(self.MERCHANTS)
        account = self._rand_account()
        otp = self._rand_otp()
        amount = self._rand_amount(150.0, 45000.0)
        curr_sym = self.rng.choice(self.CURRENCY_SYMBOLS)
        formatted_amount = self._format_amt(amount, curr_sym, allow_terse=True)
        _, time_str = self._rand_date_time()

        kind = self.rng.choice(["txn", "login", "aadhaar"])

        if kind == "txn":
            templates = [
                (
                    f"{otp} is your secret OTP for transaction of {formatted_amount} on your {bank['name']} Card **{account} at {merchant['name']}. Valid for 5 mins. Do not share OTP with anyone.",
                    amount,
                    "INR",
                    merchant["name"],
                    account,
                    None,
                ),
                (
                    f"[{header}] {otp} is your OTP for online purchase of {formatted_amount} at {merchant['name']} using Card ending {account}. Valid for 3 mins. Bank NEVER asks for OTP.",
                    amount,
                    "INR",
                    merchant["name"],
                    account,
                    None,
                ),
                (
                    f"Use OTP {otp} to approve payment of {formatted_amount} to {merchant['name']}. Generated at {time_str}. Do not disclose to anyone. - {bank['name']}",
                    amount,
                    "INR",
                    merchant["name"],
                    None,
                    time_str,
                ),
                (
                    f"OTP: {otp} for Card x{account} txn of {formatted_amount} on {merchant['name']}. Valid 180s. Never share with anyone. - {bank['name']}",
                    amount,
                    "INR",
                    merchant["name"],
                    account,
                    None,
                ),
            ]
            text, ent_amt, ent_curr, ent_merch, ent_acc, ent_time = self._choose_template(
                templates, split_role
            )
            entity = SMSEntity(
                type="otp",
                amount=ent_amt,
                currency=ent_curr,
                merchant=ent_merch,
                account=ent_acc,
                otp=otp,
                date_time=ent_time,
                category="banking",
                spam=False,
            )
        elif kind == "login":
            templates = [
                (
                    f"[{header}] {otp} is the OTP to login to your {bank['name']} NetBanking account. Valid for 3 mins. Do not share this with anyone including bank staff.",
                    None,
                    bank["name"],
                ),
                (
                    f"Dear Customer, {otp} is your OTP for registering mobile banking on A/c ending {account}. Valid for 5 minutes. - {bank['name']}",
                    account,
                    bank["name"],
                ),
                (
                    f"Your verification code for {merchant['name']} account login is {otp}. Valid for 10 mins.",
                    None,
                    merchant["name"],
                ),
            ]
            text, ent_acc, ent_merch = self._choose_template(templates, split_role)
            entity = SMSEntity(
                type="otp",
                merchant=ent_merch,
                account=ent_acc,
                otp=otp,
                category="banking",
                spam=False,
            )
        else:
            aadhaar_templates = [
                (
                    f"{otp} is your One Time Password (OTP) for Aadhaar verification. Valid for 10 minutes. Please do not share this with anyone. - UIDAI",
                    "UIDAI",
                ),
                (
                    f"Share delivery verification OTP {otp} only with {merchant['name']} executive upon receiving your order.",
                    merchant["name"],
                ),
            ]
            text, ent_merch = self._choose_template(aadhaar_templates, split_role)
            entity = SMSEntity(
                type="otp",
                merchant=ent_merch,
                otp=otp,
                category="banking",
                spam=False,
            )

        return text, entity

    def generate_bill_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        bank = self.rng.choice(self.BANKS)
        header = self._rand_header(bank)
        account = self._rand_account()
        amount = self._rand_amount(800.0, 75000.0)
        min_amount = round(amount * self.rng.uniform(0.05, 0.15), 2)
        curr_sym = self.rng.choice(self.CURRENCY_SYMBOLS)
        formatted_amount = self._format_amt(amount, curr_sym, allow_terse=True)
        formatted_min = self._format_amt(min_amount, curr_sym)
        due_date, _ = self._rand_date_time()

        b_type = self.rng.choice(["credit_card", "electricity", "telecom"])

        if b_type == "credit_card":
            templates = [
                f"[{header}] Dear Customer, your {bank['name']} Credit Card statement for Card ending {account} generated. Total Due: {formatted_amount}, Min Due: {formatted_min}, Due Date: {due_date}. Pay via NetBanking/App.",
                f"Statement alert: Total amount due on your {bank['name']} Card XX{account} is {formatted_amount}. Minimum payment {formatted_min} due on {due_date}.",
                f"Credit Card Bill Reminder: {formatted_amount} due on {due_date} for {bank['name']} Card x{account}. Pay before due date to avoid late fees.",
            ]
            text = self._choose_template(templates, split_role)
            entity = SMSEntity(
                type="bill",
                amount=amount,
                currency="INR",
                merchant=bank["name"],
                account=account,
                date_time=due_date,
                category="banking",
                spam=False,
            )
        elif b_type == "electricity":
            provider = self.rng.choice(
                [
                    "BESCOM",
                    "Tata Power",
                    "Adani Electricity",
                    "MSEDCL",
                    "Torrent Power",
                    "Mahanagar Gas",
                ]
            )
            templates = [
                f"Dear Consumer {account}, electricity bill of {formatted_amount} for your connection is due on {due_date}. Pay via UPI/portal to avoid disconnection. - {provider}",
                f"{provider} Bill Alert: Consumer No {account} bill amount {formatted_amount}. Due Date: {due_date}. Pay online now.",
            ]
            text = self._choose_template(templates, split_role)
            entity = SMSEntity(
                type="bill",
                amount=amount,
                currency="INR",
                merchant=provider,
                account=account,
                date_time=due_date,
                category="utilities",
                spam=False,
            )
        else:
            telecom = self.rng.choice(["Jio", "Airtel Postpaid", "Vi", "Airtel Fiber"])
            templates = [
                f"Bill Alert: Your {telecom} bill for mobile {account} is {formatted_amount}. Due date is {due_date}. Pay now via app to enjoy uninterrupted services.",
                f"{telecom}: Monthly bill of {formatted_amount} generated for number ending {account}, due {due_date}. AutoPay active.",
            ]
            text = self._choose_template(templates, split_role)
            entity = SMSEntity(
                type="bill",
                amount=amount,
                currency="INR",
                merchant=telecom,
                account=account,
                date_time=due_date,
                category="utilities",
                spam=False,
            )

        return text, entity

    def generate_info_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        """Generate real-world informational alerts (failed txns, mandates, balance/KYC/FASTag)."""
        bank = self.rng.choice(self.BANKS)
        header = self._rand_header(bank)
        merchant = self.rng.choice(self.MERCHANTS)
        account = self._rand_account()
        amount = self._rand_amount(50.0, 25000.0)
        bal_amount = round(self.rng.uniform(500.0, 180000.0), 2)
        curr_sym = self.rng.choice(self.CURRENCY_SYMBOLS)
        formatted_amount = self._format_amt(amount, curr_sym, allow_terse=True)
        formatted_bal = self._format_amt(bal_amount, curr_sym)
        date_str, _ = self._rand_date_time()
        ref_id = self._rand_ref()

        templates = [
            # --- Train pool ---
            (
                f"[{header}] Transaction of {formatted_amount} at {merchant['name']} on {bank['name']} Card **{account} FAILED due to incorrect PIN/limit exceeded. No amount debited.",
                amount,
                merchant["name"],
                account,
                None,
                None,
                None,
                merchant["category"],
            ),
            (
                f"UPI txn of {formatted_amount} to {merchant['vpa']} from A/c XX{account} could not be processed (Ref {ref_id}). If debited, amount will auto-refund in 48 hrs.",
                amount,
                merchant["vpa"],
                account,
                None,
                ref_id,
                None,
                merchant["category"],
            ),
            (
                f"Pre-Debit Alert: {formatted_amount} will be debited from {bank['name']} A/c *{account} on {date_str} towards {merchant['name']} AutoPay e-Mandate (Ref {ref_id[:8]}).",
                amount,
                merchant["name"],
                account,
                None,
                ref_id[:8],
                date_str,
                merchant["category"],
            ),
            (
                f"Balance Enquiry: Avl Bal in your {bank['name']} A/c XX{account} as on {date_str} is {formatted_bal}.",
                None,
                bank["name"],
                account,
                bal_amount,
                None,
                date_str,
                "banking",
            ),
            (
                f"Cheque No. {ref_id[:6]} for {formatted_amount} presented in clearing on {bank['name']} A/c **{account} on {date_str}.",
                amount,
                bank["name"],
                account,
                None,
                ref_id[:6],
                date_str,
                "banking",
            ),
            (
                f"NHAI FASTag: Low balance alert ({formatted_bal}) for Tag A/c {account}. Please recharge to avoid blacklisting at toll plazas.",
                None,
                "NHAI FASTag",
                account,
                bal_amount,
                None,
                None,
                "travel",
            ),
            # --- Eval holdout pool ---
            (
                f"Declined! Attempted spend of {formatted_amount} on {bank['name']} Card x{account} at {merchant['name']} was declined due to international usage disabled.",
                amount,
                merchant["name"],
                account,
                None,
                None,
                None,
                merchant["category"],
            ),
            (
                f"Upcoming e-Mandate: Your SIP/AutoPay of {formatted_amount} for {merchant['name']} is scheduled for {date_str} on A/c ending {account}.",
                amount,
                merchant["name"],
                account,
                None,
                None,
                date_str,
                merchant["category"],
            ),
            (
                f"[{header}] Update: Credit limit on your {bank['name']} Card ending {account} has been enhanced to {formatted_bal}.",
                None,
                bank["name"],
                account,
                bal_amount,
                None,
                None,
                "banking",
            ),
        ]

        text, ent_amt, ent_merch, ent_acc, ent_bal, ent_ref, ent_dt, ent_cat = (
            self._choose_template(templates, split_role)
        )
        return text, SMSEntity(
            type="info",
            amount=ent_amt,
            currency="INR" if ent_amt is not None or ent_bal is not None else None,
            merchant=ent_merch,
            account=ent_acc,
            balance=ent_bal,
            reference_id=ent_ref,
            date_time=ent_dt,
            category=ent_cat,
            spam=False,
        )

    def generate_spam_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        bank = self.rng.choice(self.BANKS)
        loan_amt = self.rng.choice([200000, 300000, 500000, 1000000])
        win_amt = self.rng.choice([25000, 50000, 100000])
        offer_amt = self.rng.choice([500, 1000, 1500])
        food_cap = self.rng.choice([100, 150, 200, 250])
        promo_pct = self.rng.choice([30, 40, 50, 60])
        short_link = f"http://bit.ly/{self.rng.choice(['instant-loan', 'kyc-update', 'rummy-cash', 'parcel-fee', 'win-gold', 'festive-sale'])}{self.rng.randint(100, 9999)}"
        fake_phone = f"98{self.rng.randint(10000000, 99999999)}"

        is_promo = self.rng.random() < 0.45
        if is_promo:
            promo_templates = [
                (
                    f"FLAT {promo_pct}% OFF + Extra 15% cashback on top fashion brands! Limited period festive sale on Myntra. Use code EXTRA{promo_pct} at checkout. Shop now: {short_link}",
                    SMSEntity(type="promo", merchant="Myntra", category="shopping", spam=True),
                ),
                (
                    f"Big Billion Days Alert! Up to {promo_pct}% OFF on electronics & smartphones on Flipkart starting midnight. Early access for Plus members: {short_link}",
                    SMSEntity(type="promo", merchant="Flipkart", category="shopping", spam=True),
                ),
                (
                    f"Craving dinner? Get {promo_pct}% OFF up to Rs.{food_cap} on Zomato orders tonight! Use promo TASTY{food_cap} before 11 PM. Order on Zomato app.",
                    SMSEntity(
                        type="promo",
                        amount=float(food_cap),
                        currency="INR",
                        merchant="Zomato",
                        category="food_dining",
                        spam=True,
                    ),
                ),
                (
                    f"Exclusive {bank['name']} Offer: Save Rs.{offer_amt:,} on flights booked via MakeMyTrip using your Credit Card. Code FLY{offer_amt}. {short_link}",
                    SMSEntity(
                        type="promo",
                        amount=float(offer_amt),
                        currency="INR",
                        merchant="MakeMyTrip",
                        category="travel",
                        spam=True,
                    ),
                ),
            ]
            return self._choose_template(promo_templates, split_role)

        spam_templates = [
            (
                f"Congratulations! Pre-approved Personal Loan of Rs.{loan_amt:,} approved with lowest interest rate! No documentation required. Click {short_link} to disburse money into your account.",
                SMSEntity(
                    type="spam", amount=float(loan_amt), currency="INR", category="spam", spam=True
                ),
            ),
            (
                f"Urgent Notice: Your {bank['name']} account will be blocked today due to pending KYC verification. Click {short_link} to update Aadhaar/PAN immediately to avoid suspension.",
                SMSEntity(type="spam", merchant=bank["name"], category="spam", spam=True),
            ),
            (
                f"Play Rummy & Win Real Cash! Get 100% Welcome Bonus up to Rs.{win_amt:,} on your first deposit today. Download official app: {short_link} T&C apply.",
                SMSEntity(
                    type="spam", amount=float(win_amt), currency="INR", category="spam", spam=True
                ),
            ),
            (
                f"Earn Rs.50,000 monthly working from home part-time using your smartphone! No investment needed. Limited openings. Contact on WhatsApp: +91-{fake_phone}",
                SMSEntity(type="spam", amount=50000.0, currency="INR", category="spam", spam=True),
            ),
            (
                f"Dear Customer, electricity power supply will be disconnected tonight at 9:30 PM due to unpaid bill. Immediately contact Electricity Officer at {fake_phone}. - Electricity Dept.",
                SMSEntity(type="spam", category="spam", spam=True),
            ),
            (
                f"India Post: Your parcel could not be delivered due to incomplete address & unpaid customs fee of Rs.49. Update now at {short_link}",
                SMSEntity(type="spam", amount=49.0, currency="INR", category="spam", spam=True),
            ),
            (
                f"Invest Rs.{food_cap * 10} and get Rs.{win_amt} daily return guaranteed! Join our official Telegram trading group: {short_link}",
                SMSEntity(
                    type="spam",
                    amount=float(food_cap * 10),
                    currency="INR",
                    category="spam",
                    spam=True,
                ),
            ),
            (
                f"URGENT: {bank['name']} Reward Points worth Rs.{win_amt:,} expire tonight! Click {short_link} to claim cash credit instantly.",
                SMSEntity(
                    type="spam",
                    amount=float(win_amt),
                    currency="INR",
                    merchant=bank["name"],
                    category="spam",
                    spam=True,
                ),
            ),
        ]
        return self._choose_template(spam_templates, split_role)

    def generate_single_sample(self, split_role: str = "all") -> tuple[str, SMSEntity]:
        """Generate a single SMS sample according to the configured class distribution."""
        rand = self.rng.random()
        d = self.distribution
        c1 = d["debit_ratio"]
        c2 = c1 + d["credit_refund_ratio"]
        c3 = c2 + d["otp_ratio"]
        c4 = c3 + d["bill_ratio"]
        c5 = c4 + d["info_ratio"]

        if rand < c1:
            return self.generate_debit_sample(split_role=split_role)
        if rand < c2:
            return self.generate_credit_sample(split_role=split_role)
        if rand < c3:
            return self.generate_otp_sample(split_role=split_role)
        if rand < c4:
            return self.generate_bill_sample(split_role=split_role)
        if rand < c5:
            return self.generate_info_sample(split_role=split_role)
        return self.generate_spam_sample(split_role=split_role)

    def generate_chat_sample(self, split_role: str = "all") -> SMSChatSample:
        """Generate a single sample in Hugging Face chat format."""
        sms_text, entity = self.generate_single_sample(split_role=split_role)
        return SMSChatSample(
            messages=[
                SMSChatMessage(role="system", content=self.SYSTEM_PROMPT),
                SMSChatMessage(role="user", content=sms_text),
                SMSChatMessage(role="assistant", content=entity.to_compact_json()),
            ]
        )

    @staticmethod
    def _normalize_dedup_key(sms_text: str) -> str:
        return re.sub(r"\s+", " ", sms_text.strip().lower())

    def _sample_unique_pairs(
        self,
        target_count: int,
        seen_texts: set[str],
        split_role: str = "all",
    ) -> list[tuple[str, SMSEntity]]:
        pairs: list[tuple[str, SMSEntity]] = []
        attempts = 0
        max_attempts = max(target_count * 10, 50)
        while len(pairs) < target_count and attempts < max_attempts:
            attempts += 1
            sms_text, entity = self.generate_single_sample(split_role=split_role)
            key = self._normalize_dedup_key(sms_text)
            if key not in seen_texts:
                seen_texts.add(key)
                pairs.append((sms_text, entity))
        while len(pairs) < target_count:
            pairs.append(self.generate_single_sample(split_role=split_role))
        return pairs

    def generate_dataset(
        self,
        n_samples: int = 2000,
        val_split: float = 0.10,
        test_split: float = 0.10,
        min_class_fraction: float = 0.02,
        holdout_eval_templates: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        """Generate train, val, and test splits with deduplication and class balance reporting."""
        n_test = int(n_samples * test_split)
        n_val = int(n_samples * val_split)
        n_train = n_samples - n_val - n_test

        seen_texts: set[str] = set()
        train_role = "train" if holdout_eval_templates else "all"
        eval_role = "eval" if holdout_eval_templates else "all"

        train_pairs = self._sample_unique_pairs(n_train, seen_texts, split_role=train_role)
        val_pairs = self._sample_unique_pairs(n_val, seen_texts, split_role=eval_role)
        test_pairs = self._sample_unique_pairs(n_test, seen_texts, split_role=eval_role)

        all_pairs = train_pairs + val_pairs + test_pairs
        type_counts: Counter[str] = Counter(entity.type for _, entity in all_pairs)
        logger.info(
            "Dataset class distribution",
            extra={
                "n_samples": len(all_pairs),
                "distribution": dict(type_counts),
                "holdout_eval_templates": holdout_eval_templates,
            },
        )

        if min_class_fraction > 0.0 and all_pairs:
            min_required = max(1, int(len(all_pairs) * min_class_fraction))
            for sms_type, count in type_counts.items():
                if count < min_required:
                    raise ValueError(
                        f"Class '{sms_type}' has only {count} samples "
                        f"({count / len(all_pairs):.1%} of {len(all_pairs)}), below the "
                        f"{min_class_fraction:.1%} floor ({min_required} samples). "
                        "Increase n_samples or adjust the generation distribution."
                    )

        def to_chat_dicts(pairs: list[tuple[str, SMSEntity]]) -> list[dict[str, Any]]:
            items = [
                SMSChatSample(
                    messages=[
                        SMSChatMessage(role="system", content=self.SYSTEM_PROMPT),
                        SMSChatMessage(role="user", content=sms_text),
                        SMSChatMessage(role="assistant", content=entity.to_compact_json()),
                    ]
                ).model_dump()
                for sms_text, entity in pairs
            ]
            self.rng.shuffle(items)
            return items

        return {
            "train": to_chat_dicts(train_pairs),
            "validation": to_chat_dicts(val_pairs),
            "test": to_chat_dicts(test_pairs),
        }

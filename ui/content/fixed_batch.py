"""The FIXED batch posted by the Cost & Latency tab to POST /predict_batch.

All 20 messages are SYNTHETIC: written for this project, not taken from the
training corpus or from any real person. Phone numbers use the fictional
555-01xx range, links use the reserved example.* domains, and names are
generic. The batch never changes, so latency runs are comparable over time.

The messages imitate what a small communications team's public inbound-SMS
form receives: genuine questions and feedback mixed with promotional and
scam-style spam.
"""
from __future__ import annotations

from typing import List

FIXED_BATCH_VERSION = "fixed-batch-v1"

FIXED_BATCH: List[str] = [
    "Hi, what time does the community centre open on Saturday?",
    "CONGRATULATIONS! You have WON a 1000 pound gift card. Claim now at http://prize.example.com",
    "Thanks for the update about the road closure, very helpful.",
    "URGENT: your account is locked. Verify your details at http://secure-login.example.net",
    "Is the youth football session still on this week after the rain?",
    "Free entry to win a holiday! Text WIN to 55501 now. Std rates apply.",
    "Could someone call me back about the noise complaint I sent last week?",
    "You have been selected for a cash reward. Reply YES to receive 500 today.",
    "Where can I find the recycling collection calendar for my street?",
    "Your parcel could not be delivered. Pay the 1.99 redelivery fee: http://parcel.example.org",
    "Great event yesterday, my kids loved the library storytime.",
    "Hot singles in your area want to chat! Text DATE to 55502. 18+ only.",
    "Hello, I'd like to volunteer for the park clean-up. Who do I contact?",
    "Final notice: unpaid tax refund pending. Confirm bank details at http://refund.example.com",
    "Can I bring my dog to the farmers market on Sunday?",
    "Earn 300 a day working from home! No experience needed. Reply INFO.",
    "The streetlight outside number 12 has been out for a week, please check.",
    "Crypto opportunity: double your money in 24h, guaranteed. Join at http://coin.example.net",
    "Please add me to the newsletter list, my number is 555-0142.",
    "Your mobile number has won our monthly draw! Call 555-0199 to claim your prize.",
]

assert len(FIXED_BATCH) == 20
assert all(0 < len(t) <= 1000 for t in FIXED_BATCH)

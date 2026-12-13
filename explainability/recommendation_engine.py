"""
RecommendationEngine: produces concrete next-step advice based on the
scan type and verdict.
"""


class RecommendationEngine:
    def recommend(self, scan_type: str, result: dict) -> list:
        if not result.get("valid", False):
            return ["Double-check your input and try again."]

        if scan_type == "password":
            return self._password_recommendations(result)

        verdict = result.get("verdict", "suspicious")

        if scan_type == "url":
            return self._url_recommendations(verdict)
        if scan_type == "message":
            return self._message_recommendations(verdict)
        if scan_type == "email":
            return self._email_recommendations(verdict)
        if scan_type == "website":
            return self._website_recommendations(verdict, result)
        if scan_type == "conversation":
            return self._conversation_recommendations(verdict, result)
        if scan_type == "qrcode":
            return self._qrcode_recommendations(verdict, result)

        return []

    @staticmethod
    def _url_recommendations(verdict: str) -> list:
        if verdict == "safe":
            return ["No action needed, but always verify the domain before entering credentials."]
        if verdict == "suspicious":
            return [
                "Do not enter passwords or personal information on this site.",
                "Manually type the organization's known URL instead of clicking the link.",
                "Verify the sender/source before trusting this link.",
            ]
        return [
            "Do not visit this URL.",
            "Report it to your IT/security team or via https://reportphishing.apwg.org/.",
            "If you already entered credentials, change your password immediately and enable MFA.",
        ]

    @staticmethod
    def _message_recommendations(verdict: str) -> list:
        if verdict == "safe":
            return ["No action needed."]
        if verdict == "suspicious":
            return [
                "Do not click any links or call any numbers in this message.",
                "Contact the organization directly using a number/website you already trust.",
            ]
        return [
            "Do not respond, click links, or share any personal/financial information.",
            "Block the sender and report the message as spam/phishing to your carrier or platform.",
            "If money or credentials were already shared, contact your bank and change passwords immediately.",
        ]

    @staticmethod
    def _email_recommendations(verdict: str) -> list:
        if verdict == "safe":
            return ["No action needed, but remain cautious with any attachments or links."]
        if verdict == "suspicious":
            return [
                "Verify the sender's actual email address, not just the display name.",
                "Do not click links or download attachments until verified.",
                "Contact the purported sender through a separate, known channel.",
            ]
        return [
            "Do not click links or open attachments in this email.",
            "Report the email as phishing to your email provider/IT team.",
            "Delete the email after reporting.",
        ]

    @staticmethod
    def _website_recommendations(verdict: str, result: dict) -> list:
        recs = []
        if verdict == "safe":
            recs.append("No action needed.")
        elif verdict == "suspicious":
            recs.append("Proceed with caution — avoid entering sensitive information.")
        else:
            recs.append("Avoid this website entirely, especially for logins or payments.")

        ssl_info = result.get("ssl", {})
        if ssl_info.get("checked") and not ssl_info.get("valid"):
            recs.append("The connection is not securely encrypted — never enter passwords or card details here.")

        domain_age = result.get("domain_age", {})
        if domain_age.get("age_days") is not None and domain_age["age_days"] < 90:
            recs.append("This domain was registered very recently — treat it as unverified.")

        return recs

    @staticmethod
    def _conversation_recommendations(verdict: str, result: dict) -> list:
        if verdict == "safe":
            return ["No action needed — but stay cautious if money or secrecy comes up later."]

        recs = [
            "Do not send money, gift cards, or crypto to this person — especially "
            "if you haven't met them in person or verified their identity on a video call.",
            "Reverse-image search any photos they've sent you; a stock or stolen photo "
            "is a strong signal of a fake profile.",
        ]
        if result.get("escalation_pattern_detected"):
            recs.append(
                "The pattern here (trust-building, then a payment ask) is a well-known "
                "scam shape — slow down and verify independently before responding further."
            )
        if verdict == "dangerous":
            recs.append(
                "Stop responding, and report this conversation to the platform it happened "
                "on and, if money was already sent, to your bank and local authorities "
                "(e.g. the FTC at reportfraud.ftc.gov in the US)."
            )
        return recs

    @staticmethod
    def _qrcode_recommendations(verdict: str, result: dict) -> list:
        if verdict == "safe":
            return ["No action needed."]

        recs = ["Don't scan/open this again until you've verified it through another channel."]
        for payload in result.get("payloads", []):
            if payload["payload_type"] == "crypto_address" and payload["verdict"] != "safe":
                recs.append(
                    "If this was on a sticker in a public place (parking meter, poster, "
                    "flyer), check whether it's been placed over the original code, and "
                    "report it to the venue/business."
                )
            if payload["payload_type"] == "upi":
                recs.append(
                    "A UPI QR only SENDS money. Never scan a QR or enter your UPI PIN to "
                    "receive money, whatever the other person says."
                )
                recs.append(
                    "If someone asked you to scan this for a refund, cashback or prize, stop — "
                    "it is a known fraud. Report it on cybercrime.gov.in or call 1930."
                )
            if payload["payload_type"] == "url" and payload["verdict"] != "safe":
                recs.append(
                    "Type the organization's known website address manually instead of "
                    "using this QR code."
                )
        if verdict == "dangerous":
            recs.append("Do not enter any personal or payment information after scanning this code.")
        return recs

    @staticmethod
    def _password_recommendations(result: dict) -> list:
        score = result.get("score", 0)
        recs = []
        if result.get("is_common_password"):
            recs.append("Choose a completely different password — this one is publicly known.")
        if score < 70:
            recs.append("Use at least 12 characters mixing upper/lowercase, digits, and symbols.")
            recs.append("Avoid dictionary words, names, and predictable substitutions (e.g. '@' for 'a').")
        recs.append("Use a unique password for every account, managed with a password manager.")
        recs.append("Enable multi-factor authentication (MFA) wherever available.")
        return recs


recommendation_engine = RecommendationEngine()

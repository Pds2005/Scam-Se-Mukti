"""
RiskExplainer: turns a detector's raw output into a plain-language
explanation a non-technical user can understand.
"""


class RiskExplainer:
    VERDICT_SUMMARY = {
        "safe": "This looks safe based on the signals we checked.",
        "suspicious": "This has some warning signs and deserves caution.",
        "dangerous": "This shows strong signs of being malicious. Avoid interacting with it.",
    }

    def explain(self, scan_type: str, result: dict) -> dict:
        if not result.get("valid", False):
            return {
                "summary": result.get("error", "Unable to analyze the input."),
                "details": [],
            }

        if scan_type == "password":
            return self._explain_password(result)
        if scan_type == "qrcode":
            return self._explain_qrcode(result)

        verdict = result.get("verdict", "suspicious")
        risk_score = result.get("risk_score", 0)
        summary = self.VERDICT_SUMMARY.get(verdict, "")

        if scan_type == "conversation" and result.get("scam_type_label"):
            summary = f"{result['scam_type_label']}. {summary}" if result.get("scam_type") != "none" else summary

        details = list(result.get("triggered_signals", []))
        details += list(result.get("live_flags", []))
        details += list(result.get("header_flags", []))

        if scan_type == "email" and result.get("body_analysis"):
            details += result["body_analysis"].get("triggered_signals", [])

        if not details:
            details.append("No specific red flags were detected in this scan.")

        confidence_note = None
        source = result.get("confidence_source")
        if source == "heuristic_fallback":
            confidence_note = (
                "No trained ML model was found, so this result comes from a "
                "transparent rule-based heuristic rather than the trained classifier."
            )

        return {
            "summary": f"{summary} (risk score: {risk_score}/100)",
            "verdict": verdict,
            "risk_score": risk_score,
            "details": details,
            "confidence_note": confidence_note,
        }

    @staticmethod
    def _explain_qrcode(result: dict) -> dict:
        verdict = result.get("verdict", "suspicious")
        risk_score = result.get("risk_score", 0)
        summary = RiskExplainer.VERDICT_SUMMARY.get(verdict, "")
        count = result.get("qr_code_count", 0)
        summary = f"{count} QR code(s) found. {summary} (risk score: {risk_score}/100)"

        details = []
        for i, payload in enumerate(result.get("payloads", [])):
            prefix = f"QR code {i + 1} ({payload['payload_type']}): "
            for s in payload.get("triggered_signals", []):
                details.append(prefix + s)
        if not details:
            details.append("No specific red flags were detected in this scan.")

        return {
            "summary": summary,
            "verdict": verdict,
            "risk_score": risk_score,
            "details": details,
            "confidence_note": None,
        }

    @staticmethod
    def _explain_password(result: dict) -> dict:
        strength = result.get("strength", "unknown")
        score = result.get("score", 0)
        details = list(result.get("issues", []))
        if not details:
            details.append("No issues found — this password meets all checked criteria.")
        return {
            "summary": f"Password strength: {strength} ({score}/100).",
            "verdict": strength,
            "risk_score": 100 - score,
            "details": details,
            "confidence_note": None,
        }


risk_explainer = RiskExplainer()

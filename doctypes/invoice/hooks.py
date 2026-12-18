"""Arithmetic an invoice must satisfy. A mismatch usually means a misread digit."""

TOLERANCE = 0.01


def validate(data, document):
    issues = []
    lines = [item["amount"] for item in data.get("line_items") or [] if "amount" in item]
    subtotal, tax, total = data.get("subtotal"), data.get("tax"), data.get("total")
    if lines and subtotal is not None and abs(sum(lines) - subtotal) > TOLERANCE:
        issues.append(("subtotal", f"line items add up to {sum(lines):.2f}, not {subtotal:.2f}"))
    if subtotal is not None and total is not None and abs(subtotal + (tax or 0) - total) > TOLERANCE:
        issues.append(("total", f"subtotal plus tax is {subtotal + (tax or 0):.2f}, not {total:.2f}"))
    if data.get("issue_date") and data.get("due_date") and data["due_date"] < data["issue_date"]:
        issues.append(("due_date", "due date is before the issue date", "warning"))
    return issues

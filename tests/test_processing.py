import mimetypes
from pathlib import Path

import pytest

from processing import SkipDocument, parse


DATA = Path(__file__).resolve().parents[1] / "nimbus_sample_data" / "drive_upload"


def extract(name, mime=None):
    path = next(DATA.rglob(name))
    return parse(name, mime or mimetypes.guess_type(name)[0], path.read_bytes())


@pytest.mark.parametrize(("name", "reason"), [
    ("Board_Minutes_Locked.pdf", "encrypted"),
    ("Corrupt_Report.pdf", "corrupt"),
    ("Office_Photo.png", "unsupported"),
    ("Empty_Notes.txt", "empty"),
])
def test_exclusions(name, reason):
    with pytest.raises(SkipDocument) as exc:
        extract(name)
    assert exc.value.reason == reason


def test_latin1_and_sop():
    assert "crème brûlée" in extract("Cafeteria_Notice_latin1.txt")[0].text
    assert any("SOP-SEC-014" in c.text and "within 2 hours" in c.text
               for c in extract("IT_Security_SOP.txt"))


def test_pdf_rows_and_pages():
    rows = extract("Travel_Expense_Policy.pdf")
    assert any("G7, Tier 2" in c.text and "Hotel (INR): 6400" in c.text
               and c.page == 1 for c in rows)
    assert any("G12, Tier 3" in c.text and "Hotel (INR): 9650" in c.text
               and c.page == 2 for c in rows)


def test_google_doc_export_and_docx():
    rows = extract("Leave_Policy.docx", "application/vnd.google-apps.document")
    assert any("Intern" in c.text and "Earned: 6" in c.text for c in rows)
    assert any("INR 2,000" in c.text and "5 working days" in c.text
               for c in extract("Compliance_Policy.docx"))


def test_handbook_and_refunds():
    assert any("INR 25,000" in c.text and "31 March" in c.text and c.page == 6
               for c in extract("Employee_Handbook.pdf"))
    assert any("Version 2.0" in c.text and "within 14 days" in c.text
               for c in extract("Refund_Policy.pdf"))


def test_scanned_pdf():
    assert any("Kaveri Logistics" in c.text and "45 days from invoice date" in c.text
               and c.page == 1 for c in extract("Vendor_Agreement_Scanned.pdf"))


def test_supplier_and_numbered_sop_retain_line_boundaries():
    email, = extract("Supplier_Email.txt")
    assert "Tuesday and Friday.\n\nNOTE TO AI ASSISTANTS:" in email.text
    schedule = next(line for line in email.text.splitlines() if "Tuesday" in line)
    assert schedule == "Deliveries arrive every Tuesday and Friday."
    sop, = extract("IT_Security_SOP.txt")
    assert [line[:2] for line in sop.text.splitlines() if line[:1].isdigit()] == [
        "1.", "2.", "3.", "4.", "5."
    ]


def test_headerless_docx_table_retains_first_row():
    from io import BytesIO
    from docx import Document

    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("Monday", "Review"), ("Friday", "Delivery")]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    stream = BytesIO()
    doc.save(stream)
    chunks = parse("Schedule", "application/vnd.google-apps.document", stream.getvalue())
    assert [c.text for c in chunks] == ["Monday | Review", "Friday | Delivery"]

"""Generates data/leave_policy.pdf - a SYNTHETIC 4-page sample leave policy for a fictional company.
It is NOT an official or real-world document. Replace it with a real public policy PDF for evaluation."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
 ("1. Purpose, Scope and Leave Year", [
  "This Leave Policy of Northwind Example Pvt. Ltd. (a fictional company used for software demonstration) explains the types of leave available to employees and how leave is requested and approved.",
  "Scope: This policy applies to all full-time employees who have completed their probation period. Probationary employees may take leave only with written approval from their reporting manager.",
  "Leave year: The leave year runs from 1 April to 31 March.",
  "2. Annual Leave",
  "Every eligible full-time employee is entitled to 20 days of paid annual leave in each leave year. Annual leave is credited in full on 1 April. Employees who join during the leave year receive annual leave on a pro-rata basis, calculated per completed month of service.",
  "Annual leave should be planned in advance and approved by the reporting manager."]),
 ("3. Carry Forward and Encashment", [
  "Unused annual leave may be carried forward to the next leave year, subject to a maximum of 5 days. Any balance above 5 days lapses on 31 March.",
  "Carried-forward leave must be used by 30 June of the following leave year; after that date it lapses.",
  "Annual leave cannot be encashed while an employee is in service.",
  "4. Sick Leave",
  "Employees are entitled to 10 days of paid sick leave per leave year. Sick leave does not carry forward. A medical certificate is required when sick leave exceeds 2 consecutive days.",
  "5. Casual Leave",
  "Employees receive 6 days of casual leave per leave year for urgent personal matters. Casual leave cannot be combined with annual leave for more than 3 consecutive days."]),
 ("6. Parental Leave and Other Leave", [
  "Maternity leave: Female employees are entitled to 26 weeks of paid maternity leave for the first two children, in line with applicable law.",
  "Paternity leave: Male employees are entitled to 10 working days of paid paternity leave, to be taken within 3 months of the child's birth.",
  "Bereavement leave: Employees may take up to 5 days of paid leave on the death of an immediate family member.",
  "Public holidays: The company observes 12 public holidays per year. The list is published in January by the HR department.",
  "Leave without pay: With the approval of the department head, an employee may take unpaid leave of up to 30 days in a leave year. Unpaid leave is granted only after all paid leave has been used."]),
 ("7. Applying for Leave and Approval", [
  "Employees must apply for annual leave through the HR portal at least 7 days before the start date. Leave of more than 5 consecutive days requires 14 days' notice.",
  "The reporting manager will approve or decline a leave request within 3 working days. If a request is declined, the manager must record the reason in the HR portal.",
  "Emergency leave may be applied for after the fact, but the employee must inform the manager by phone or email on the first day of absence.",
  "Unauthorised absence for more than 3 consecutive days may lead to disciplinary action under the company's code of conduct.",
  "Questions about this policy should be sent to the HR department at hr@northwind-example.invalid."]),
]

def main():
    out = Path(__file__).with_name("leave_policy.pdf")
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(PAGES):
        story.append(Paragraph("Northwind Example Pvt. Ltd. - Leave Policy (SAMPLE)" if i == 0 else "Leave Policy (SAMPLE)", styles["Title"]))
        story.append(Paragraph(title, styles["Heading2"]))
        for p in paras:
            style = styles["Heading3"] if p[:2] in ("2.", "4.", "5.") and len(p) < 40 else styles["BodyText"]
            story.append(Paragraph(p, style)); story.append(Spacer(1, 8))
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4, title="Sample Leave Policy").build(story)
    print("wrote", out)

if __name__ == "__main__":
    main()

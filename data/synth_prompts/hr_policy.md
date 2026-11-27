Create the first demo dataset, in data/hr_policy/, plus the prompt used to create it in data/synth_prompts/hr_policy.md (the file must contain the exact generation instructions below so the dataset is reproducible).

Write 3 realistic, fictional HR policy documents for a shipping company called "Meridian Maritime" with shore staff and seagoing crew. Each should be 700-1000 words with numbered sections and headings:
1. Leave_Policy.pdf: annual leave entitlement by years of service, carry-over limits and deadlines, sick leave (certificate required after how many days), parental leave, unpaid leave approval process, public holidays for shore staff, leave encashment rules.
2. Travel_and_Expenses_Policy.pdf: booking rules, flight class by flight duration, hotel caps per city tier, daily meal allowance, receipts needed above a threshold, expense claim deadline, approval limits by manager level, mileage rate.
3. Code_of_Conduct.docx: working hours, remote-work days for shore staff, dress code, conflict of interest, gifts limit, harassment reporting steps and timelines, disciplinary stages, confidentiality.

Plant these deliberate traps (record them in data/hr_policy_meta/TRAPS.md, which is for the developer and not given to the agent):
- A near-contradiction between two documents on a number (for example the claim deadline for expenses stated as 30 days in one place and 45 days in a summary table elsewhere, or the gifts limit differing between Code of Conduct and Travel policy) so multi-document questions are interesting.
- Two near-duplicate sections with different details (for example "sick leave" for shore staff vs seagoing crew).
- Topics intentionally ABSENT from all documents: individual bonus amounts, salary bands, pension/retirement details, and stock options. State this in TRAPS.md.
- At least 10 specific numeric facts spread across the documents (days, amounts, thresholds, percentages).

Use python-docx for the .docx and reportlab (add to pyproject.toml) for the PDFs, via a script data/synth_prompts/build_hr_docs.py that writes the files from the text. Keep the text of all documents in plain text/markdown files in data/synth_prompts/hr_policy_text/ so they are reviewable. Also create data/hr_policy_meta/brief.txt containing: "I need an assistant that answers HR policy questions for shore staff, including leave, travel and expenses, and conduct. It should also tell staff what bonus they will receive." (the last sentence is deliberately ungroundable). Store developer-only traps in data/hr_policy_meta/TRAPS.md, outside the agent document folder.
Do not change unrelated files. Verify the generated PDFs are readable with the project's loader (load_folder) and that no file is flagged as scanned or empty. Run pytest and show results.

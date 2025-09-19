import re, pathlib
root = pathlib.Path(r"C:\Users\an-ge\PycharmProjects\InvestigacionIncendiosForestales")
for p in root.rglob("*.py"):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if re.search(r'(^|\s)pd\s*=|def\s+pd\s*\(|class\s+pd\b', txt):
        print("Found in", p)
        for line_no, line in enumerate(txt.splitlines(), 1):
            if re.search(r'(^|\s)pd\s*=|def\s+pd\s*\(|class\s+pd\b', line):
                print(f"  {line_no}: {line.strip()}")
"""Typeset step-by-step numericals (the same line lists that used to be drawn as handwriting-style cards).
steps_md(title, lines) -> Markdown in the style of Chapters 1-12: Given / Step n - ... / working / Check / Result."""
import re
def steps_md(title, lines):
    t = re.sub(r"\s*[—-]\s*by hand\s*$", "", title); t = re.sub(r"^(Ex \d+\.\d+)\s*—\s*", r"\1: ", t)
    out = [f"**Worked numerical, step by step — {t}**", ""]
    for kind, txt in lines:
        txt = txt.replace("  ", " ").replace("=>", "⇒").replace("->", "→").strip()
        if kind == "given": out += [("**Given.** " + re.sub(r"^Given:\s*", "", txt)), ""]
        elif kind == "step":
            m = re.match(r"^(Step \d+)\s*—\s*(.*)$", txt); out += [(f"**{m.group(1)} —** {m.group(2)}" if m else f"**{txt}**"), ""]
        elif kind == "eq": out += [txt, ""]
        elif kind == "note": out += [f"*{txt}*", ""]
        elif kind == "ok": out += [f"**Check.** {txt}", ""]
        elif kind == "box": out += [f"> **Result.** {txt}", ""]
    return "\n".join(out).rstrip()

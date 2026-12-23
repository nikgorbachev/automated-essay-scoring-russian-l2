"""Phase 6 verification tests for articles/iteration-0/main.tex and references.bib."""

from __future__ import annotations

import pathlib
import re
import unittest


ART_DIR = pathlib.Path("articles/iteration-0")
MAIN_TEX = ART_DIR / "main.tex"
REFS_BIB = ART_DIR / "references.bib"


class TestPhase6Manuscript(unittest.TestCase):
    def setUp(self):
        self.tex = MAIN_TEX.read_text(encoding="utf-8")
        self.bib = REFS_BIB.read_text(encoding="utf-8")

    def test_all_inputs_and_figures_exist(self):
        inputs = re.findall(r"\\input\{([^}]+)\}", self.tex)
        graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.tex)
        self.assertGreaterEqual(len(inputs), 5)
        self.assertEqual(len(graphics), 5)
        for inp in inputs:
            p = ART_DIR / (inp if inp.endswith(".tex") else inp + ".tex")
            self.assertTrue(p.exists(), f"Missing table input: {p}")
        for g in graphics:
            p = ART_DIR / g
            self.assertTrue(p.exists(), f"Missing figure: {p}")

    def test_citations_and_references_complete(self):
        full_tex = self.tex
        for inp in re.findall(r"\\input\{([^}]+)\}", self.tex):
            p = ART_DIR / (inp if inp.endswith(".tex") else inp + ".tex")
            full_tex += "\n" + p.read_text(encoding="utf-8")

        bib_keys = set(re.findall(r"@\w+\{([^,]+),", self.bib))
        cite_groups = re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", full_tex)
        cited = {k.strip() for grp in cite_groups for k in grp.split(",")}

        self.assertEqual(cited - bib_keys, set(), f"Undefined citation keys: {cited - bib_keys}")
        self.assertEqual(bib_keys - cited, set(), f"Unused bib keys: {bib_keys - cited}")

        labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
        refs = set(re.findall(r"\\ref\{([^}]+)\}", full_tex))
        self.assertEqual(refs - labels, set(), f"Undefined refs: {refs - labels}")

    def test_latex_syntax_and_zero_legacy_bugs(self):
        cleaned_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in self.tex.splitlines()]
        cleaned = "\n".join(cleaned_lines)

        # Balanced \begin / \end
        stack = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", cleaned):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack and stack[-1] == env, f"Mismatched end{{{env}}}")
                stack.pop()
        self.assertEqual(stack, [], f"Unclosed environments: {stack}")

        # Balanced braces
        depth = 0
        for i, ch in enumerate(cleaned):
            if i > 0 and cleaned[i - 1] == "\\":
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                self.assertGreaterEqual(depth, 0)
        self.assertEqual(depth, 0)

        # No unescaped '#'
        bad_hash = [(idx + 1, l) for idx, l in enumerate(cleaned_lines) if re.search(r"(?<!\\)#", l)]
        self.assertEqual(bad_hash, [], f"Unescaped #: {bad_hash}")

        # No unescaped '_' outside math/equation environments/commands
        bad_us = []
        in_eq = False
        for idx, l in enumerate(cleaned_lines, 1):
            if r"\begin{equation}" in l:
                in_eq = True
                continue
            if r"\end{equation}" in l:
                in_eq = False
                continue
            if in_eq:
                continue
            s = re.sub(r"\$[^$]*\$", "", l)
            s = re.sub(r"\\(label|ref|input|includegraphics|cite[a-z]*|bibliography)(?:\[[^\]]*\])*\{[^}]*\}", "", s)
            if re.search(r"(?<!\\)_", s):
                bad_us.append((idx, l))
        self.assertEqual(bad_us, [], f"Unescaped _: {bad_us}")

        # Zero legacy thesis bugs / hallucinations
        banned = [
            "WHAT ELSE",
            "scarsity",
            "firoozi2023",
            "1,138",
            "1{,}138",
            "0.868",
            "61%",
            "61\\%",
            "Eric Nyberg",
            "Kolak",
            "two-layer MLP before the ordinal",
        ]
        for b in banned:
            self.assertNotIn(b, self.tex, f"Legacy bug string found in main.tex: {b}")
            self.assertNotIn(b, self.bib, f"Legacy bug string found in references.bib: {b}")

        # Verify corrected CORAL & CORN venues in references.bib
        self.assertIn("Pattern Recognition Letters", self.bib)
        self.assertIn("Pattern Analysis and Applications", self.bib)
        self.assertIn("volume  = {29}", self.bib)


if __name__ == "__main__":
    unittest.main()

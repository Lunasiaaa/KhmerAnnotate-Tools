"""Tests for tools/apply_curation.py. Made-up sentences only."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from checker.ner_io import Document, Sentence, read_export, read_source
from checker.label_checker import load_rules
from checker.validate_export import validate
from tools.apply_curation import (TAB_CHECK, TAB_DIS, TAB_MISSED, TAB_MULTI, TAB_NEVER, TAB_TYPE, Curator, ParseError,
                                  Sent, full_name_candidates, parse_row_decision, read_xlsx, write_conllu)

LANGUAGE = "ភាសា"  # "language": a name right after it gets no label (5.1)
PROVINCE = "ខេត្ត"


def sent(file, sid, text, spans=None):
    return Sent(file, sid, text.split(), dict(spans or {}))


def curator(*sents):
    return Curator({(s.file, s.sid): s for s in sents}, load_rules())


def document(name, rows):
    """rows: (sid, text, tags as a space-separated string)."""
    return Document(Path(f"{name}.tsv"), "tsv3",
                    [Sentence(t.split(), g.split(), sid, t, i) for i, (sid, t, g) in enumerate(rows)])


class ParseTests(unittest.TestCase):
    def test_keep(self):
        self.assertEqual(parse_row_decision("ok (type word outside)"), [("keep",)])
        self.assertEqual(parse_row_decision("keep as is (glued, 3.7)"), [("keep",)])

    def test_set_and_two_spans(self):
        self.assertEqual(parse_row_decision("trim span to: [Alpha] LOC"), [("set", "Alpha", "LOC", None)])
        self.assertEqual(parse_row_decision("two spans (4.6): [Alpha Union] ORG + [AU] ORG; brackets outside"),
                         [("set", "Alpha Union", "ORG", None), ("set", "AU", "ORG", None)])
        self.assertEqual(parse_row_decision("extend ORG span to [Beta Group]"), [("set", "Beta Group", "ORG", None)])
        self.assertEqual(parse_row_decision("[Gamma Dam] LOC + ( [Gamma] LOC ) (4.6)"),
                         [("set", "Gamma Dam", "LOC", None), ("set", "Gamma", "LOC", None)])

    def test_relabel_and_add_at_word(self):
        self.assertEqual(parse_row_decision("relabel existing [AU] ORG → LOC (4.4) and add [AU] LOC at word 7"),
                         [("relabel_text", "AU", "ORG", "LOC"), ("set", "AU", "LOC", 7)])
        self.assertEqual(parse_row_decision("relabel PER → ORG"), [("relabel_ref", "PER", "ORG")])
        self.assertEqual(parse_row_decision("relabel Delta LOC → ORG (4.4); X stays outside"),
                         [("relabel_text", "Delta", "LOC", "ORG")])

    def test_remove_and_no_span(self):
        self.assertEqual(parse_row_decision("remove span (direction, Section 6)"), [("remove_ref",)])
        self.assertEqual(parse_row_decision("remove existing [Zeta Act] ORG (a law); do not add"),
                         [("remove_text", "Zeta Act", "ORG"), ("no_label",)])
        self.assertEqual(parse_row_decision("no span (Section 6: generic)"), [("no_label",)])

    def test_unreadable(self):
        with self.assertRaises(ParseError):
            parse_row_decision("")
        with self.assertRaises(ParseError):
            parse_row_decision("think about it later")

    def test_full_name_candidates(self):
        names = full_name_candidates("Omega Office / Omega Bureau (full name as written). Skip in x")
        self.assertIn("Omega Office", names)
        self.assertIn("Omega Bureau", names)


class RowLevelTests(unittest.TestCase):
    def test_new_span_replaces_overlapping_span_and_logs_it(self):
        s = sent("main_01", "a-1", "the Ministry of Delta said", {(3, 4): "LOC"})
        c = curator(s)
        ops = parse_row_decision("[Ministry of Delta] ORG")
        self.assertEqual(c.run_row(s, ops, [(3, 4)], [(3, 4)], _ctx(TAB_CHECK, 2)), "changed")
        self.assertEqual(s.spans, {(1, 4): "ORG"})
        self.assertEqual([(x["before"], x["after"]) for x in c.changes],
                         [("[Delta] LOC", ""), ("", "[Ministry of Delta] ORG")])
        self.assertIn("overlaps", c.changes[0]["note"])

    def test_text_not_found_is_not_applied(self):
        s = sent("main_01", "a-1", "Alpha met Beta", {(0, 1): "PER"})
        c = curator(s)
        ops = parse_row_decision("[Alpha] PER + [Gamma] LOC")
        self.assertEqual(c.run_row(s, ops, [(0, 1)], [(0, 1)], _ctx(TAB_CHECK, 3)), "not applied")
        self.assertEqual(s.spans, {(0, 1): "PER"})  # nothing half-done
        self.assertEqual(len(c.not_applied), 1)

    def test_add_at_word(self):
        s = sent("main_01", "a-1", "Delta and Delta", {(0, 1): "LOC"})
        c = curator(s)
        c.run_row(s, parse_row_decision("add span [Delta] LOC at word 3"), [], [(0, 1)], _ctx(TAB_CHECK, 4))
        self.assertEqual(s.spans, {(0, 1): "LOC", (2, 3): "LOC"})

    def test_later_tab_cannot_undo_row_level_fix(self):
        s = sent("main_01", "a-1", "Delta Bank opened", {(0, 1): "LOC"})
        c = curator(s)
        c.run_row(s, parse_row_decision("[Delta Bank] ORG"), [(0, 1)], [(0, 1)], _ctx(TAB_CHECK, 5))
        c.apply_missed([{"_row": 9, "string": "Delta Bank", "decision (label / skip)": "skip", "notes": None,
                         "files": "main_01"}])
        self.assertEqual(s.spans, {(0, 2): "ORG"})
        self.assertTrue(c.not_applied[0]["reason"].startswith("conflict with Checker errors row 5"))

    def test_type_word_row_removes_span_right_after(self):
        s = sent("main_01", "a-1", "in region North today", {(2, 3): "LOC"})
        c = curator(s)
        c.apply_type_words([{"_row": 7, "list": "type word", "file": "main_01", "sent_id": "a-1", "word": "region",
                             "token / span": "region", "next word": "North", "result / label": "outside",
                             "decision": "remove span (direction, Section 6)"}])
        self.assertEqual(s.spans, {})


class StringLevelTests(unittest.TestCase):
    def test_missed_skips_after_language_word_and_inside_spans(self):
        a = sent("main_02", "b-1", f"Delta and {LANGUAGE} Delta", {})
        b = sent("main_02", "b-2", "Delta Union met", {(0, 2): "ORG"})
        c = curator(a, b)
        c.apply_missed([{"_row": 3, "string": "Delta", "decision (label / skip)": "LOC", "notes": None,
                         "files": "main_02"}])
        self.assertEqual(a.spans, {(0, 1): "LOC"})
        self.assertEqual(b.spans, {(0, 2): "ORG"})

    def test_missed_only_after_word(self):
        a = sent("main_02", "b-1", f"{PROVINCE} Kappa and Kappa road", {(3, 4): "LOC"})
        c = curator(a)
        c.apply_missed([{"_row": 4, "string": "Kappa", "decision (label / skip)": f"LOC after {PROVINCE}, else skip",
                         "notes": None, "files": "main_02"}])
        self.assertEqual(a.spans, {(1, 2): "LOC"})

    def test_missed_skip_keeps_span_followed_by_a_name(self):
        a = sent("main_02", "b-1", "central bank Delta said", {(0, 2): "ORG", (2, 3): "LOC"})
        b = sent("main_02", "b-2", "the central bank said", {(1, 3): "ORG"})
        c = curator(a, b)
        c.apply_missed([{"_row": 5, "string": "central bank", "decision (label / skip)": "skip",
                         "notes": "generic; ORG only with a country or name", "files": "main_02"}])
        self.assertEqual(a.spans, {(0, 2): "ORG", (2, 3): "LOC"})
        self.assertEqual(b.spans, {})

    def test_missed_sub_span_and_partly_labelled_occurrence(self):
        a = sent("main_02", "b-1", "Ministry Delta Omega said", {(2, 3): "LOC"})
        c = curator(a)
        c.apply_missed([{"_row": 6, "string": "Ministry Delta Omega", "decision (label / skip)": "ORG",
                         "notes": "span [Ministry Delta] + [Omega] LOC (4.8)", "files": "main_02"}])
        self.assertEqual(a.spans, {(0, 2): "ORG", (2, 3): "LOC"})

    def test_multi_variant_relabel_extend_and_none(self):
        a = sent("main_03", "c-1", "United Delta and Delta", {(1, 2): "LOC"})
        b = sent("main_03", "c-2", "this party left", {(0, 2): "ORG"})
        c = curator(a, b)
        c.apply_multi_variant([
            {"_row": 2, "variant": "United Delta", "decision span": "United Delta", "decision label": "LOC",
             "files": "main_03"},
            {"_row": 3, "variant": "this party", "decision span": "(none)", "decision label": "no span",
             "files": "main_03"}])
        self.assertEqual(a.spans, {(0, 2): "LOC"})
        self.assertEqual(b.spans, {})

    def test_multi_variant_per_occurrence(self):
        a = sent("main_04", "d-1", "Rights Board of Alpha met Rights Board of Beta", {})
        c = curator(a)
        c.apply_multi_variant([{"_row": 4, "variant": "Rights Board",
                                "decision span": "main_04 1st: Rights Board of Alpha | main_04 2nd: "
                                                 "Rights Board of Beta", "decision label": "ORG",
                                "files": "main_04"}])
        self.assertEqual(a.spans, {(0, 4): "ORG", (5, 9): "ORG"})

    def test_never_labelled_full_name(self):
        a = sent("main_05", "e-1", "the Omega Office of Trade said", {})
        c = curator(a)
        c.apply_never_labelled([{"_row": 5, "candidate text": "Omega Office", "is ORG? (Y/N)": "Y",
                                 "decision span": "Omega Office of Trade (full name)", "files": "main_05"}])
        self.assertEqual(a.spans, {(1, 5): "ORG"})

    def test_inconsistent_make_all(self):
        a = sent("main_06", "f-1", "Theta spoke", {(0, 1): "LOC"})
        b = sent("main_07", "g-1", "Theta left", {(0, 1): "PER"})
        c = curator(a, b)
        c.apply_checker([{"_row": 8, "check": "inconsistent", "annotator": "(across files)", "file": None,
                          "sent_id": None, "label": "LOC/PER", "span": "Theta", "detail": "", "fix": "make all PER"}])
        self.assertEqual((a.spans, b.spans), ({(0, 1): "PER"}, {(0, 1): "PER"}))


class GoldTests(unittest.TestCase):
    def test_agreed_spans_plus_final_column(self):
        a = document("main_37", [("h-1", "Alpha visited Beta City today", "B-PER O B-LOC I-LOC O")])
        b = document("main_37", [("h-1", "Alpha visited Beta City today", "B-PER O B-LOC O O")])
        c = Curator({}, load_rules())
        row = {"_row": 2, "file": "main_37", "sent_id": "h-1", "annotator_a": "Ann", "span_a": "Beta City",
               "label_a": "LOC", "annotator_b": "Bo", "span_b": "Beta", "label_b": "LOC", "final": "[Beta City] LOC"}
        c.build_gold("main_37", a, b, ["Ann", "Bo"], [(TAB_DIS[1], row)])
        self.assertEqual(c.sents[("main_37", "h-1")].spans, {(0, 1): "PER", (2, 4): "LOC"})
        self.assertEqual(c.not_applied, [])

    def test_unresolved_disagreement_is_reported(self):
        a = document("main_38", [("i-1", "Alpha left", "B-PER O")])
        b = document("main_38", [("i-1", "Alpha left", "O O")])
        c = Curator({}, load_rules())
        c.build_gold("main_38", a, b, ["Ann", "Bo"], [])
        self.assertEqual(c.sents[("main_38", "i-1")].spans, {})
        self.assertIn("no workbook row", c.not_applied[0]["reason"])


class OutputTests(unittest.TestCase):
    def test_conllu_round_trip_and_xlsx_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "main_09.conllu"
            source.write_text("# sent_id = j-1\n# text = Alpha Beta.\n"
                              "1\tAlpha\t_\t_\t_\t_\t_\t_\t_\t_\n"
                              "2\tBeta\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
                              "3\t.\t_\t_\t_\t_\t_\t_\t_\t_\n\n", encoding="utf-8")
            s = sent("main_09", "j-1", "Alpha Beta .", {(0, 2): "ORG"})
            write_conllu(source, {("main_09", "j-1"): s}, "main_09", tmp / "out.conllu")
            doc = read_export(tmp / "out.conllu")
            self.assertEqual(doc.sentences[0].tags, ["B-ORG", "I-ORG", "O"])
            issues, _ = validate(doc, read_source(source))
            self.assertEqual(issues, [])

            book = tmp / "book.xlsx"
            sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                     '<row r="1"><c r="A1" t="inlineStr"><is><t>file</t></is></c>'
                     '<c r="B1" t="inlineStr"><is><t>count</t></is></c></row>'
                     '<row r="2"><c r="A2" t="inlineStr"><is><t>main_01</t></is></c><c r="B2"><v>3</v></c></row>'
                     '</sheetData></worksheet>')
            with zipfile.ZipFile(book, "w") as z:
                z.writestr("xl/workbook.xml",
                           '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                           'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                           '<sheets><sheet name="Tab" sheetId="1" r:id="rId1"/></sheets></workbook>')
                z.writestr("xl/_rels/workbook.xml.rels",
                           '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                           '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
                z.writestr("xl/worksheets/sheet1.xml", sheet)
            self.assertEqual(read_xlsx(book), {"Tab": [{"_row": 2, "file": "main_01", "count": 3}]})


def _ctx(tab, row):
    from tools.apply_curation import Ctx
    return Ctx(tab, row)


# keep the tab-name imports used (documents which tabs the tests touch)
_TABS = (TAB_MULTI, TAB_NEVER, TAB_MISSED, TAB_TYPE)

if __name__ == "__main__":
    unittest.main()

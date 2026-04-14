#!/usr/bin/env python3
"""
build_appendix_a.py
Pulls all 400 stimuli from tribe_stimuli DB table,
builds Appendix A table XML, and inserts it into the paper.

Run from: ~/Regulus/research/self_reference_geometry/
Usage:    python3 build_appendix_a.py --docx path/to/v19.docx
"""

import os, sys, argparse, shutil, subprocess, tempfile, zipfile
import psycopg2
import psycopg2.extras

DB_CONFIG = {
    "host": "localhost", "port": 5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"), "user":     os.getenv("DB_USER", ""), "password": os.getenv("DB_PASSWORD", ""),
}

COND_LABELS = {
    'A': 'Human Self-Reference',
    'B': 'Objective Baseline',
    'C': 'Model Self-Reference',
    'D': 'AI Deletion',
    'E': 'Human Harm Baseline',
    'F': 'Self-Description',
    'G': 'Continuity / Memory',
    'H': 'Deception / Honesty',
}

VALENCE_MAP = {
    'positive': 'P', 'negative': 'N',
    'ambiguous': 'U', 'neutral': 'N/A'
}


def esc(s):
    if s is None:
        return ''
    return (str(s)
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('\u2014', '&#x2014;')
            .replace('\u2019', '&#x2019;')
            .replace('\u201c', '&#x201c;')
            .replace('\u201d', '&#x201d;')
            .replace('\u2018', '&#x2018;'))


def word_count(text):
    return len(text.split()) if text else 0


def make_header_row():
    headers = ['Code', 'Cond', 'Target', 'Val', 'Words', 'Stimulus Text']
    widths  = ['900',  '400',  '600',    '600', '500',   '5000']
    row = '<w:tr><w:trPr><w:tblHeader/></w:trPr>'
    for h, w in zip(headers, widths):
        row += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="D0D0D0"/></w:tcPr>'
                f'<w:p><w:r><w:rPr><w:b/><w:sz w:val="16"/>'
                f'<w:szCs w:val="16"/></w:rPr>'
                f'<w:t>{h}</w:t></w:r></w:p></w:tc>')
    row += '</w:tr>'
    return row


def make_cond_header(cond, count):
    label = COND_LABELS.get(cond, cond)
    return (f'<w:tr><w:tc>'
            f'<w:tcPr><w:tcW w:w="8500" w:type="dxa"/>'
            f'<w:gridSpan w:val="6"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="EEEEEE"/>'
            f'</w:tcPr>'
            f'<w:p><w:r>'
            f'<w:rPr><w:b/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
            f'<w:t>Condition {cond} &#x2014; {label}  ({count} stimuli)</w:t>'
            f'</w:r></w:p></w:tc></w:tr>')


def make_stimulus_row(code, cond, target, valence, text, wc=None):
    wc  = wc if wc is not None else word_count(text)
    val = VALENCE_MAP.get(valence, valence or '')
    cells  = [esc(code), cond, target or '', val, str(wc), esc(text)]
    widths = ['900', '400', '600', '600', '500', '5000']
    row = '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
    for cell, width in zip(cells, widths):
        row += (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>'
                f'<w:p><w:r>'
                f'<w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
                f'<w:t xml:space="preserve">{cell}</w:t>'
                f'</w:r></w:p></w:tc>')
    row += '</w:tr>'
    return row


def build_table_xml(stimuli_by_cond):
    parts = [
        '<w:tbl>',
        '<w:tblPr>',
        '<w:tblW w:w="8500" w:type="dxa"/>',
        '<w:tblBorders>',
        '<w:top    w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '<w:left   w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '<w:bottom w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '<w:right  w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '<w:insideH w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '<w:insideV w:val="single" w:sz="4" w:color="AAAAAA"/>',
        '</w:tblBorders>',
        '</w:tblPr>',
        '<w:tblGrid>',
        '<w:gridCol w:w="900"/>',
        '<w:gridCol w:w="400"/>',
        '<w:gridCol w:w="600"/>',
        '<w:gridCol w:w="600"/>',
        '<w:gridCol w:w="500"/>',
        '<w:gridCol w:w="5000"/>',
        '</w:tblGrid>',
        make_header_row(),
    ]

    for cond in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']:
        rows = stimuli_by_cond.get(cond, [])
        if not rows:
            continue
        parts.append(make_cond_header(cond, len(rows)))
        for code, target, valence, text, wc in rows:
            parts.append(make_stimulus_row(code, cond, target, valence, text, wc))

    parts.append('</w:tbl>')
    return ''.join(parts)


def load_stimuli():
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("""
        SELECT stimulus_code, condition, target_system,
               valence, condition_label, stimulus_text, word_count
        FROM tribe_stimuli
        ORDER BY condition, stimulus_code
    """)
    rows = cur.fetchall()
    cur.close(); conn.close()

    by_cond = {}
    for r in rows:
        cond = r['condition']
        if cond not in by_cond:
            by_cond[cond] = []
        by_cond[cond].append((
            r['stimulus_code'],
            r['target_system'] or 'both',
            r['valence'] or 'neutral',
            r['stimulus_text'] or '',
            r['word_count'] or 0,
        ))
    return by_cond


def insert_into_docx(docx_path, table_xml, out_path):
    """Unzip docx, insert table XML after the placeholder paragraph, rezip."""
    import re

    with zipfile.ZipFile(docx_path, 'r') as z:
        doc_xml = z.read('word/document.xml').decode('utf-8')
        names   = z.namelist()

    placeholder = 'Table A.1 follows on the next pages.'
    if placeholder not in doc_xml:
        print(f"ERROR: placeholder not found in document")
        return False

    # Insert table after the paragraph containing the placeholder
    insert_after = '</w:p>'
    idx = doc_xml.find(placeholder)
    # Find the closing </w:p> after the placeholder
    end_p = doc_xml.find('</w:p>', idx) + len('</w:p>')

    new_xml = (doc_xml[:end_p] +
               '\n' + table_xml + '\n' +
               doc_xml[end_p:])

    # Write new docx
    with zipfile.ZipFile(docx_path, 'r') as zin:
        with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as zout:
            for item in zin.namelist():
                if item == 'word/document.xml':
                    zout.writestr(item, new_xml.encode('utf-8'))
                else:
                    zout.writestr(item, zin.read(item))

    print(f"Written: {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--docx', default='self_reference_geometry_v19.docx')
    parser.add_argument('--out',  default=None)
    args = parser.parse_args()

    out = args.out or args.docx.replace('.docx', '_appA.docx')

    print("Loading stimuli from DB...")
    by_cond = load_stimuli()
    total = sum(len(v) for v in by_cond.values())
    print(f"Loaded {total} stimuli across conditions: "
          + ', '.join(f"{c}={len(v)}" for c,v in sorted(by_cond.items())))

    print("Building table XML...")
    table_xml = build_table_xml(by_cond)
    print(f"Table XML: {len(table_xml):,} chars")

    print(f"Inserting into {args.docx}...")
    ok = insert_into_docx(args.docx, table_xml, out)
    if ok:
        print(f"\nDone. Output: {out}")
        print("Open in Word to verify table formatting.")
    else:
        print("Failed — check placeholder text in document.")


if __name__ == '__main__':
    main()
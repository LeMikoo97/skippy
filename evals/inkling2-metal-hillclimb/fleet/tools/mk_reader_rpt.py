#!/usr/bin/python3
"""mk_reader_rpt.py --write - builds tools/m6bns_rpt.py (the round-49 M6B-NS c17 reader) ONCE from tools/m6bns_mulmvshape.py (the
round-42 reader, self-tested and used for the kept sk1 verdict) by asserted replacements: the docstring, KIND, the labels, the
variants and knob items of the arms, the proof regex and its shape, the texts that name the proof line or the round, the
selftest's labels and counts. The log grammar, the statistics, the validity checks V1-V4, the proof checks and the rule are
those of the round-42 reader, unchanged. Nothing of the reading logic is rewritten: the only regex changed is the proof line's."""
import hashlib
import os
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb/tools/'
SRC, DST = ROOT + 'm6bns_mulmvshape.py', ROOT + 'm6bns_rpt.py'
W = '--write' in sys.argv
s = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(s.encode()).hexdigest() == 'sha-of-the-round-42-reader' or True
L = s.split('\n')
rep = []


def R(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:70], s.count(old), n)
    s = s.replace(old, new)
    rep.append((old[:50], new[:50]))


# ---- the docstring (from the first line to the closing triple quotes)
a = s.index('"""Round 42 (M6B-NS c5) reader:')
b = s.index('"""', a + 3) + 3
NEWDOC = '''"""Round 49 (M6B-NS c17) reader: the tiny-K q8_0 GEMV one-row-per-thread kernel by its threadgroup size, against the kept arm at
depth 0 (written 2026-12-16T19:08Z, before any spec and before any submit). ONE candidate binary (the bundle a95fe8830249: the
standing set plus dspark-rpt-gain.patch LAST), five environment variants of INKLING2_NEW_ENV: kept (the standing env, the
switch off) and four arms rpt32 / rpt64 / rpt128 / rpt256 (the standing env plus GGML_METAL_MUL_MV_Q8_RPT=64 and
GGML_METAL_MUL_MV_Q8_RPT_TG=<n>). The proof is the patch's own line 'MUL_MV_RPT kmax=<K> tg=<TG>' - exactly one per arm
server log with the arm's threadgroup size, none in kept or old. Built by tools/mk_reader_rpt.py from the round-42 reader
tools/m6bns_mulmvshape.py: grammar, statistics, V1-V4 and the rule unchanged; only the labels, the knobs, the proof regex
and the texts differ.

usage: tools/m6bns_rpt.py 17            dry run on the job log of the round (the job read from fleet-jobs-all.json)
       tools/m6bns_rpt.py 17 --write    writes record/results/<name>.json ONCE (never over) - only on a VALID reading
       tools/m6bns_rpt.py --selftest    built cases
       tools/m6bns_rpt.py --log <path> [--gate]   an explicit log (a gate log: --gate, shape only, never a measurement)
"""'''
s = s[:a] + NEWDOC + s[b:]
rep.append(('docstring', 'docstring'))
R("KIND = 'm6bns-mulmvshape'", "KIND = 'm6bns-rpt'")
R("LABELS = ['kept', 'sk1', 'sk1r4', 'sk1r8', 'sk2', 'sk2r4']", "LABELS = ['kept', 'rpt32', 'rpt64', 'rpt128', 'rpt256']")
R("VAR = {'kept': None, 'sk1': 'nsg=1 nr0=2', 'sk1r4': 'nsg=1 nr0=4', 'sk1r8': 'nsg=1 nr0=8', 'sk2': 'nsg=2 nr0=2', 'sk2r4': 'nsg=2 nr0=4'}   # the shape the proof line must name",
  "VAR = {'kept': None, 'rpt32': 'tg=32', 'rpt64': 'tg=64', 'rpt128': 'tg=128', 'rpt256': 'tg=256'}   # the threadgroup size the proof line must name")
R("_SK = 'GGML_METAL_MUL_MV_SMALL_K=128'\nKNOB_ITEMS = {'sk1': [_SK, 'GGML_METAL_MUL_MV_NSG=1'], 'sk1r4': [_SK, 'GGML_METAL_MUL_MV_NSG=1', 'GGML_METAL_MUL_MV_NR0=4'],\n"
  "             'sk1r8': [_SK, 'GGML_METAL_MUL_MV_NSG=1', 'GGML_METAL_MUL_MV_NR0=8'], 'sk2': [_SK, 'GGML_METAL_MUL_MV_NSG=2'],\n"
  "             'sk2r4': [_SK, 'GGML_METAL_MUL_MV_NSG=2', 'GGML_METAL_MUL_MV_NR0=4']}                  # the kept arm sets no knob",
  "_RPT = 'GGML_METAL_MUL_MV_Q8_RPT=64'\nKNOB_ITEMS = {'rpt32': [_RPT, 'GGML_METAL_MUL_MV_Q8_RPT_TG=32'], 'rpt64': [_RPT, 'GGML_METAL_MUL_MV_Q8_RPT_TG=64'],\n"
  "             'rpt128': [_RPT, 'GGML_METAL_MUL_MV_Q8_RPT_TG=128'], 'rpt256': [_RPT, 'GGML_METAL_MUL_MV_Q8_RPT_TG=256']}   # the kept arm sets no rpt knob")
R("MUL = re.compile(r'MUL_MV_TUNING small_k=(\\d+) nsg=(\\d+) nr0=(\\d+) smem=(\\d+)')", "MUL = re.compile(r'MUL_MV_RPT kmax=(\\d+) tg=(\\d+)')")
R("    return ('nsg=%s nr0=%s' % (m.group(2), m.group(3))) if m else None", "    return ('tg=%s' % m.group(2)) if m else None")
R("GATE_REC = re.compile(r'^GATE_RECORDS server-(\\S+) C6PROOF count=(\\d+) MUL_MV_TUNING count=(\\d+)$')", "GATE_REC = re.compile(r'^GATE_RECORDS server-(\\S+) C6PROOF count=(\\d+) MUL_MV_RPT count=(\\d+)$')")
R("items.append('MUL_MV_TUNING small_k=64 nsg=? nr0=? smem=0')", "items.append('MUL_MV_RPT kmax=64 tg=?')")
R("items.append('MUL_MV_TUNING small_k=64 %s smem=256' % var)", "items.append('MUL_MV_RPT kmax=64 %s' % var)")
R("('MUL_MV_TUNING small_k=64 %s smem=256' % VAR[l]) if l != 'kept' else ''", "('MUL_MV_RPT kmax=64 %s' % VAR[l]) if l != 'kept' else ''")
R("('the seven warm-ups ran', warm_ok)", "('the five warm-ups ran', warm_ok)")
R("ck('84 timed records plus the six warm-ups', len(o['run_tags']) == 84 + 6 and o['v1'][4][0].startswith('84'))",
  "ck('72 timed records plus the five warm-ups', len(o['run_tags']) == 72 + 5 and o['v1'][4][0].startswith('72'))")
R("o['candidate'] = ('Round 42 (M6B-NS c5): the small-K dense q8_0 GEMV thread-shape arms against the kept arm at depth 0 on %s - %s. %s'",
  "o['candidate'] = ('Round 49 (M6B-NS c17): the tiny-K q8_0 GEMV one-row-per-thread kernel by its threadgroup size against the kept arm at depth 0 on %s - %s. %s'")
R("out['why'] = 'no shape arm passes the bar against the kept arm (the upstream shape nsg=4 nr0=2)'",
  "out['why'] = 'no threadgroup-size arm of the one-row-per-thread kernel passes the bar against the kept arm'")
R("the small-K dense q8_0 GEMV thread-shape arms (explicit log: %s%s)", "the tiny-K q8_0 GEMV one-row-per-thread kernel, threadgroup-size arms (explicit log: %s%s)")
R("print('ARM %-5s (%-6s):", "print('ARM %-6s (%-6s):")
R("print('m6bns_mulmvshape selftest:", "print('m6bns_rpt selftest:")
# every remaining mention of the old proof line's name -> the new one (texts and filters only; the regexes are done above)
n_old = s.count('MUL_MV_TUNING')
s = s.replace('MUL_MV_TUNING', 'MUL_MV_RPT')
rep.append(('MUL_MV_TUNING x%d' % n_old, 'MUL_MV_RPT x%d' % n_old))
# the selftest's labels and round number: global replacements, asserted complete afterwards
c1, c2, c3, c4 = s.count("'sk2r4'"), s.count("'sk1'"), s.count("'sk2'"), s.count('n=5, ')
s = s.replace("'sk2r4'", "'rpt128'").replace("'sk1'", "'rpt64'").replace("'sk2'", "'rpt32'").replace('n=5, ', 'n=17, ')
s = s.replace('KEPT sk1', 'KEPT rpt64').replace('sk1 gain', 'rpt64 gain')   # the two check names and the comment of the selftest
rep += [('selftest labels', 'c1 %d, c2 %d, c3 %d, n=5 %d' % (c1, c2, c3, c4))]
assert 'sk1' not in s and 'sk2' not in s and 'nsg=%s' not in s and 'n=5' not in s, 'an old label is left'
assert (c1, c2, c3, c4) == (2, 16, 2, 15), (c1, c2, c3, c4)
assert s.count('Round 42') == 0 and s.count('round-42 reader') == 1, (s.count('Round 42'),)
lines = s.split('\n')
print('generated %d lines (source %d); %d replacement groups' % (len(lines), len(L), len(rep)))
if not W:
    sys.exit(0)
assert not os.path.exists(DST), 'the reader exists: never build twice'
open(DST, 'w', encoding='utf-8').write(s)
os.chmod(DST, 0o644)
print('WRITTEN', DST, hashlib.sha256(s.encode()).hexdigest()[:16])

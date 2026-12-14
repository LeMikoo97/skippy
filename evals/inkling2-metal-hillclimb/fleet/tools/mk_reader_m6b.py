#!/usr/bin/python3
"""mk_reader_m6b.py - derive the M6 b reader of Round 37 (M6B-NS) from the c7 reader, every change asserted; never overwrites.

    tools/m3uns_c7.py       -> tools/m6bns_c7.py        (the docstring head, the job-name prefix, the selftest banner)
    tools/m3uns_dispatch.py -> tools/m6bns_dispatch.py  (the docstring head, the job-name prefix, the round-7 delegate: its import and its call)
The reading logic is untouched: the same arms, the same validity checks V1-V4, the same proof rule, the same decision rule.
"""
import os

D = os.path.dirname(os.path.abspath(__file__)) + '/'


def mk(src, dst, reps):
    t = open(D + src, encoding='utf-8').read()
    for a, b in reps:
        assert t.count(a) == 1, (src, t.count(a), a[:60])
        t = t.replace(a, b, 1)
    assert not os.path.exists(D + dst), 'exists: ' + dst
    fd = os.open(D + dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(t)
    assert open(D + dst, encoding='utf-8').read() == t
    print('%s -> %s | %d lines, %d asserted changes' % (src, dst, t.count('\n'), len(reps)))


mk('m3uns_c7.py', 'm6bns_c7.py', [
    ('"""m3uns_c7.py - read the residual-query A/B of the M3 Ultra climb (Round 34, climb round c7); called as `tools/m3uns_dispatch.py 7`.',
     '"""m6bns_c7.py - read the residual-query A/B of round 34 c7 ON THE M6 B (Round 37, M6B-NS); called as `tools/m6bns_dispatch.py 7`.\n\n'
     'A copy of tools/m3uns_c7.py made by tools/mk_reader_m6b.py: ONLY this docstring head, the job-name prefix and the selftest banner differ\n'
     '(asserted); the reading logic is untouched.\n\nOriginal head: m3uns_c7.py - read the residual-query A/B of the M3 Ultra climb (Round 34, climb round c7).'),
    ("NAME = 'skippy-inkling2-m3uns-c%s-m3ultra-'", "NAME = 'skippy-inkling2-m6bns-c%s-m6b-'"),
    ("print('m3uns_c7 selftest: %d checks OK' % n)", "print('m6bns_c7 selftest: %d checks OK' % n)"),
])
mk('m3uns_dispatch.py', 'm6bns_dispatch.py', [
    ('"""m3uns_dispatch.py - read the dispatch-class A/B of the M3 Ultra climb (Round 34, climb round c6).',
     '"""m6bns_dispatch.py - read round 34 c7 on the M6 B (Round 37, M6B-NS): a copy of tools/m3uns_dispatch.py made by tools/mk_reader_m6b.py.\n\n'
     'Only this docstring head, the job-name prefix and the round-7 delegate differ (asserted); the original docstring follows.\n\n'
     'Original head: m3uns_dispatch.py - read the dispatch-class A/B of the M3 Ultra climb (Round 34, climb round c6).'),
    ("NAME = 'skippy-inkling2-m3uns-c%s-m3ultra-'", "NAME = 'skippy-inkling2-m6bns-c%s-m6b-'"),
    ('        import m3uns_c7\n', '        import m6bns_c7\n'),
    ('        return m3uns_c7.main()', '        return m6bns_c7.main()'),
])
assert 'm3uns_c7' not in open(D + 'm6bns_dispatch.py', encoding='utf-8').read(), 'a stale delegate reference'
assert open(D + 'm6bns_c7.py', encoding='utf-8').read().count('m3uns_c7') == 2, 'only the two docstring mentions may remain'

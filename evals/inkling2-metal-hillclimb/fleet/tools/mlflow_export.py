#!/usr/bin/python3
"""mlflow_export.py - log every rebuilt fleet result file into the lab's MLflow (dry run by default).

usage: mlflow_export.py [--write] [<result file name> ...]
One MLflow run per fleet job: tags (job id, round, device, kind, machine), params (protocol, node, candidate),
metrics (per-arm tokens per second and robust means, paired gains and standard errors, round-18 depth means,
round-20 bandwidth, round-29 gate) and two artifacts (the result file and the job log).
The tracking URI and credentials come from the environment; this script never prints them.
"""
import json
import os
import re
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
R = D + '/record/results/'
EXP = 'skippy-inkling2-fleet-hillclimb'
os.environ['MLFLOW_DISABLE_AGENT_HINT'] = '1'


def rounds(o):
    k = o['kind']
    m = {}
    if k == 'ab':
        a = o['ab']
        for name, arm in a['arms'].items():
            m['tps/' + name] = arm['mean_tps']
            m['tps_robust/' + name] = arm['robust_mean_tps']
        for ref, d in a['pairs'].items():
            for name, e in d.items():
                m['gain_pct/%s/%s' % (ref, name)] = e['mean_gain_pct']
                m['se_pct/%s/%s' % (ref, name)] = e['se_pct'] or 0.0
                m['pairs_positive/%s/%s' % (ref, name)] = e['pairs_positive']
                m['n_pairs/%s/%s' % (ref, name)] = e['n']
        m['ids_identical'] = 1.0 if a['ids_identical'] else 0.0
        m['n_ids_distinct'] = len(a['ids'])
    elif k == 'depth-sweep':
        for dep, d in o['depths'].items():
            m['d%s/robust_tps' % dep] = d['robust_mean_tps']
            m['d%s/mean_tps' % dep] = d['mean_all_tps']
            m['d%s/n_outliers' % dep] = len(d['outlier_runs'])
    elif k == 'floors':
        for b in o['membench']:
            for buf in b['buffers']:
                m['membench/pass%d_p50_gbps' % b['pass']] = buf['p50_gbps']
                m['membench/pass%d_noise_pct' % b['pass']] = buf['noise_pct']
        m['shapes/measured'] = len(o['shapes'])
    elif k == 'knobs':
        m['knobs/sets'] = len(o['knob_sets'])
        m['shapes/measured'] = len(o['shapes'])
    elif k in ('m3uns-profile', 'm6bns-profile'):
        # round 34 c2: the depth-0 profile job of the M3 Ultra climb (tools/m3uns_profile.py writes the file);
        # round 39 c2: the same profile on the M6 (tools/m6bns_profile.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        m['d0/mean_tps'] = f((o.get('tok_s') or {}).get('uninstrumented_mean'))
        m['d0/T_ms_per_token'] = f(o.get('T_ms_per_token'))
        m['profile/E_ms'] = f(o.get('E_ms'))
        m['profile/K_ms'] = f(o.get('K_ms'))
        m['profile/E_over_T'] = f(o.get('E_over_T'))
        m['profile/wall_ms'] = f((o.get('pipe') or {}).get('wall_ms'))
        m['profile/tok_s_max'] = f((o.get('bounds') or {}).get('tok_s_max'))
        m['valid'] = 1.0 if o.get('valid') else 0.0
        for c, v in sorted((o.get('class_table') or {}).items()):
            m['profile/exec_ms/' + c] = f(v.get('exec_ms_per_compute'))
    elif k in ('m3uns-nodeprofile', 'm6bns-nodeprofile'):   # round 40 c3 of the M6 climb: tools/m6bns_nodeprof.py writes the file
        # round 34 c3: the op-level depth-0 profile of the M3 Ultra climb (tools/m3uns_nodeprof.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        t = o.get('tok_s') or {}
        m['d0/mean_tps'] = f(t.get('mean'))
        m['d0/node_tps'] = f(t.get('node_mean'))
        m['d0/T_ms_per_token'] = f(o.get('T_ms_per_token'))
        m['profile/gpu_ms_per_compute_instrumented'] = f(o.get('gpu_ms_per_compute_instrumented'))
        m['profile/groups_per_compute'] = f(o.get('groups_per_compute'))
        m['profile/noop_groups_per_compute'] = f(o.get('noop_groups_per_compute'))
        m['profile/c0_us'] = f(o.get('c0_us'))
        for nm in ('small', 'big'):
            d = o.get(nm) or {}
            m['profile/%s_raw_ms' % nm] = f(d.get('raw_ms'))
            m['profile/%s_corrected_ms' % nm] = f(d.get('corrected_ms'))
            m['profile/%s_groups_per_compute' % nm] = f(d.get('groups_per_compute'))
        m['profile/matmul_family_raw_ms'] = f((o.get('matmul_family') or {}).get('raw_ms'))
        m['profile/moe_raw_ms'] = f((o.get('moe') or {}).get('raw_ms'))
        m['profile/moe_share_of_family_pct_corrected'] = f((o.get('hypothesis_moe') or {}).get('share_pct_corrected'))
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['profile/small_raw_share_pct'] = f((o.get('small') or {}).get('raw_share_pct'))
        m['profile/small_corrected_share_pct'] = f((o.get('small') or {}).get('corrected_share_pct'))
        m['hypothesis_holds'] = 1.0 if ((o.get('hypothesis') or {}).get('result') == 'holds') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
    elif k == 'm3uns-varsweep':
        # round 34 c4: the depth-0 iq2_xxs variant sweep (tools/m3uns_varsweep.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        p = o.get('plain') or {}
        m['d0/mean_tps'] = f(p.get('mean_tps'))
        m['d0/spread_pct'] = f(p.get('spread_pct'))
        m['d0/T_ms_per_token'] = f(o.get('plain_T_ms'))
        for r in (o.get('ranked') or []):
            m['arm_tps/' + r['arm']] = f(r.get('mean_tps'))
        for r in ([p] if p else []) + list(o.get('ranked') or []):
            if r.get('arm') and 'delta_pct' in r:
                m['delta_pct/' + r['arm']] = f(r['delta_pct'])
                m['delta_ms/' + r['arm']] = f(r.get('delta_ms'))
        h = o.get('hypothesis') or {}
        m['bar_pct'] = f(h.get('bar_pct'))
        m['best_delta_pct'] = f((h.get('best') or {}).get('delta_pct'))
        m['candidate'] = 1.0 if h.get('result') == 'candidate' else 0.0
        m['bound_ms_per_token'] = f((o.get('bound') or {}).get('c3_bound_ms_per_token'))
        m['valid'] = 1.0 if o.get('state') == 'MEASURED' else 0.0
    elif k == 'm3uns-fasweep':
        # round 34 c5/c5b: the depth-0 FA vec decode-configuration sweep (tools/m3uns_fasweep.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        p = o.get('plain') or {}
        m['d0/mean_tps'] = f(p.get('mean_tps'))
        m['d0/spread_pct'] = f(p.get('spread_pct'))
        m['d0/T_ms_per_token'] = f(o.get('plain_T_ms'))
        m['d0/runs'] = f(len(p.get('tps_runs') or []))
        for r in (o.get('rows') or []):
            m['arm_tps/' + r['arm']] = f(r.get('mean_tps'))
            if 'delta_pct' in r:
                m['delta_pct/' + r['arm']] = f(r['delta_pct'])
                m['delta_ms/' + r['arm']] = f(r.get('delta_ms'))
            if r.get('fired') is not None:
                m['fired/' + r['arm']] = 1.0 if r['fired'] else 0.0
        h = o.get('hypothesis') or {}
        m['bar_pct'] = f(h.get('bar_pct'))
        m['candidate'] = 1.0 if h.get('result') == 'candidate' else 0.0
        if h.get('delta_pct') is not None:
            m['candidate_delta_pct'] = f(h['delta_pct'])
        c = o.get('control') or {}
        m['control_delta_pct'] = f(c.get('delta_pct'))
        m['control_ok'] = 1.0 if c.get('ok') else 0.0
        m['control_line_pct'] = f(c.get('line_pct'))
        m['device/gpu_family'] = f((o.get('families') or [None])[0])
        m['device/kv_dtype'] = f((o.get('dtypes') or [None])[0])
        m['valid'] = 1.0 if o.get('state') == 'MEASURED' else 0.0
    elif k in ('m3uns-c11', 'm6bns-c11'):        # round 34 c11 on the M3 Ultra; round 38 c11 on the M6 (tools/m6bns_c11.py)
        # round 34 c11: the host-side call-stack PROFILE at depth 0 (tools/m3uns_c11.py writes the file); a profile round: no verdict
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        p = o.get('plain') or {}
        m['d0/mean_tps'] = f(p.get('mean_tps'))
        m['d0/spread_pct'] = f(p.get('spread_pct'))
        m['d0/T_ms_per_token'] = f(o.get('plain_T_ms'))
        m['d0/runs'] = f(len(p.get('tps_runs') or []))
        for r in (o.get('rows') or []):
            m['arm_tps/' + r['arm']] = f(r.get('mean_tps'))
            if 'delta_pct' in r:
                m['delta_pct/' + r['arm']] = f(r['delta_pct'])
            m['proven/' + r['arm']] = 1.0 if r.get('proven') else 0.0
        c = o.get('control_band') or {}
        m['control_delta_pct'] = f(c.get('delta_pct'))
        m['control_ok'] = 1.0 if c.get('ok') else 0.0
        st = o.get('sample_totals') or {}
        m['samples/blocks'] = f(len(o.get('samples') or {}))
        m['samples/counts_all'] = f(st.get('all'))
        m['samples/counts_non_idle'] = f(st.get('non_idle'))
        for name, s in (o.get('shares') or {}).items():
            m['share_all_pct/' + name] = f(s.get('all_pct'))
            if s.get('nonidle_pct') is not None:
                m['share_nonidle_pct/' + name] = f(s['nonidle_pct'])
        h = o.get('hypothesis') or {}
        m['backend_nonidle_pct'] = f(h.get('backend_nonidle_pct'))
        m['hypothesis_bar_pct'] = f(h.get('bar_pct'))
        m['hypothesis_holds'] = 1.0 if h.get('result') == 'holds' else 0.0
        m['valid'] = 1.0 if o.get('state') == 'MEASURED' else 0.0
    elif k == 'm3uns-c10':
        # round 34 c10: the depth-0 sweep of the backend default optimization passes (tools/m3uns_c10.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        p = o.get('plain') or {}
        m['d0/mean_tps'] = f(p.get('mean_tps'))
        m['d0/spread_pct'] = f(p.get('spread_pct'))
        m['d0/T_ms_per_token'] = f(o.get('plain_T_ms'))
        m['d0/runs'] = f(len(p.get('tps_runs') or []))
        knob_arms = [r for r in (o.get('rows') or []) if r['arm'] not in ('plain', 'base') and not r.get('reference')]
        for r in (o.get('rows') or []):
            m['arm_tps/' + r['arm']] = f(r.get('mean_tps'))
            if 'delta_pct' in r:
                m['delta_pct/' + r['arm']] = f(r['delta_pct'])
                m['delta_ms/' + r['arm']] = f(r.get('delta_ms'))
            m['proven/' + r['arm']] = 1.0 if r.get('proven') else 0.0
        h = o.get('hypothesis') or {}
        m['bar_pct'] = f(h.get('bar_pct'))
        m['candidate'] = 1.0 if h.get('result') == 'candidate' else 0.0
        if h.get('delta_pct') is not None:
            m['candidate_delta_pct'] = f(h['delta_pct'])
        c = o.get('control_band') or {}
        m['control_delta_pct'] = f(c.get('delta_pct'))
        m['control_ok'] = 1.0 if c.get('ok') else 0.0
        m['control_line_pct'] = f(c.get('line_pct'))
        m['arms_proven'] = f(sum(1 for r in knob_arms if r.get('proven')))
        m['arms_not_proven'] = f(len(o.get('not_proven') or []))
        m['families_observable'] = f(sum(1 for v in (o.get('observable') or {}).values() if v))
        m['families_waived'] = f(len(o.get('waived') or []))
        m['best_delta_pct'] = f((o.get('best') or {}).get('delta_pct'))
        m['valid'] = 1.0 if o.get('state') == 'MEASURED' else 0.0
    elif k == 'm3uns-c9':
        # round 34 c9/c9b: the depth-0 dispatch-mechanics sweep of the Metal backend's own knobs (tools/m3uns_c9.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        p = o.get('plain') or {}
        m['d0/mean_tps'] = f(p.get('mean_tps'))
        m['d0/spread_pct'] = f(p.get('spread_pct'))
        m['d0/T_ms_per_token'] = f(o.get('plain_T_ms'))
        m['d0/runs'] = f(len(p.get('tps_runs') or []))
        knob_arms = [r for r in (o.get('rows') or []) if r['arm'] not in ('plain', 'base') and not r.get('reference')]
        for r in (o.get('rows') or []):
            m['arm_tps/' + r['arm']] = f(r.get('mean_tps'))
            if 'delta_pct' in r:
                m['delta_pct/' + r['arm']] = f(r['delta_pct'])
                m['delta_ms/' + r['arm']] = f(r.get('delta_ms'))
            m['proven/' + r['arm']] = 1.0 if r.get('proven') else 0.0
        h = o.get('hypothesis') or {}
        m['bar_pct'] = f(h.get('bar_pct'))
        m['candidate'] = 1.0 if h.get('result') == 'candidate' else 0.0
        if h.get('delta_pct') is not None:
            m['candidate_delta_pct'] = f(h['delta_pct'])
        c = o.get('control_band') or {}
        m['control_delta_pct'] = f(c.get('delta_pct'))
        m['control_ok'] = 1.0 if c.get('ok') else 0.0
        m['control_line_pct'] = f(c.get('line_pct'))
        m['arms_proven'] = f(sum(1 for r in knob_arms if r.get('proven')))
        m['arms_not_proven'] = f(len(o.get('not_proven') or []))
        m['families_observable'] = f(sum(1 for v in (o.get('observable') or {}).values() if v))
        m['families_waived'] = f(len(o.get('waived') or []))
        m['best_delta_pct'] = f((o.get('best') or {}).get('delta_pct'))
        m['valid'] = 1.0 if o.get('state') == 'MEASURED' else 0.0
    elif k == 'm1u-null':
        # round 36 r0: the M1 Ultra round-zero job, a NULL A/B that builds the measurement (tools/m1uns_report.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for a, v in sorted((o.get('means') or {}).items()):
            m['tps/' + a.replace('-', '_')] = f(v)
            m['spread_pct/' + a.replace('-', '_')] = f(((o.get('v4') or {}).get('spread_pct') or {}).get(a))
        for dep in ('0', '7'):
            g = o.get('null_d' + dep) or {}
            m['null_gain_pct/d' + dep] = f(g.get('mean_pct'))
            m['null_se_pct/d' + dep] = f(g.get('se_pct'))
            m['null_pairs/d' + dep] = len(g.get('pair_gains_pct') or [])
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['procedure_adopted'] = 1.0 if (o.get('rule') or {}).get('outcome') == 'a' else 0.0
        m['records_clean'] = 1.0 if (o.get('v3') or {}).get('records_clean') else 0.0
    elif k == 'favec-sweep':
        # round 36 r0 gate / the c5 gate's own reader output: the FA vec configuration table's cells
        m['gate/gpu_family'] = o['gpu_family']
        m['gate/g1_pass'] = 1.0 if o['gate_g1'] == 'PASS' else 0.0
        m['gate/g1_closed'] = 1.0 if o['gate_g1'] == 'CLOSED' else 0.0
        for label, g in o['gate'].items():
            if g.get('gain_vs_table_pct') is not None:
                m['gate/%s_gain_pct' % label] = g['gain_vs_table_pct']
            if g.get('noise_pct') is not None:
                m['gate/%s_noise_pct' % label] = g['noise_pct']
        if o['candidate']:
            m['gate/candidate_q'] = o['candidate'][0]
            m['gate/candidate_ne'] = o['candidate'][1]
        m['gate/table_q'] = o['table_cfg_at_fleet_point'][0]
        m['gate/table_ne'] = o['table_cfg_at_fleet_point'][1]
        m['gate/n_cells'] = o['n_cells']
    elif k == 'm3uns-dispatch':
        # round 34 c6: the dispatch-class A/B of the M3 Ultra climb (tools/m3uns_dispatch.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        for key, tag in (('gain_d0', 'decision'), ('gain_d0_vs_old', 'vs_old'), ('kept_vs_old_d0', 'kept_vs_old'), ('gain_d7', 'd7')):
            g = o.get(key) or {}
            m['gain_pct/' + tag] = f(g.get('mean_pct'))
            m['se_pct/' + tag] = f(g.get('se_pct'))
            m['pairs_positive/' + tag] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + tag] = f(g.get('n'))
            m['robust_gain_pct/' + tag] = f(g.get('robust_gain_pct'))
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        pr = (o.get('proof_reduction') or [{}])[0]
        m['proof/step_dispatches'] = f(pr.get('step_dispatches'))
        m['proof/step_c6_groups'] = f(pr.get('step_c6_groups'))
        m['proof/step_c6_elided'] = f(pr.get('step_c6_elided'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_six_arms') else 0.0
    elif k in ('m6bns-iq2var', 'm6bns-iq2mode'):
        # round 41 c4 of the M6 climb: the iq2_xxs MoE expert GEMV variant arms (tools/m6bns_iq2var.py writes the file);
        # round 45 c13: the iq2_xxs MoE gate/up GEMV selector-mode arms kept | cg | f4c_oh beside old, environment-only (tools/m6bns_iq2mode.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_positive/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            m['gain_d7_pct/' + lab] = f((a.get('gain_d7_reported_only') or {}).get('mean_pct'))
            m['kept/' + lab] = 1.0 if a.get('decision') == 'KEPT' else 0.0
            m['revert/' + lab] = 1.0 if a.get('decision') == 'REVERT' else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['falsified'] = 1.0 if o.get('decision') == 'FALSIFIED' else 0.0
        m['v3/kept_vs_r39_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'm6bns-mulmvshape':
        # round 42 c5 of the M6 climb: the small-K dense q8_0 GEMV thread-shape arms (tools/m6bns_mulmvshape.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_positive/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            m['gain_d7_pct/' + lab] = f((a.get('gain_d7_reported_only') or {}).get('mean_pct'))
            m['kept/' + lab] = 1.0 if a.get('decision') == 'KEPT' else 0.0
            m['revert/' + lab] = 1.0 if a.get('decision') == 'REVERT' else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['falsified'] = 1.0 if o.get('decision') == 'FALSIFIED' else 0.0
        m['v3/kept_vs_r39_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'm6bns-rpt':
        # round 49 c17 of the M6 climb: the tiny-K q8_0 GEMV one-row-per-thread kernel, threadgroup-size arms (tools/m6bns_rpt.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for key, v in (o.get('means') or {}).items():     # kept_d0, old_d0, rpt32_d0 ... and the depth-7 means (reported only)
            m['tps/' + key] = f(v)
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_positive/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            g7 = a.get('gain_d7') or a.get('gain_d7_reported_only') or {}
            m['gain_d7_pct/' + lab] = f(g7.get('mean_pct'))
            m['neutral/' + lab] = 1.0 if a.get('decision') == 'NEUTRAL' else 0.0
            m['kept/' + lab] = 1.0 if a.get('decision') == 'KEPT' else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['falsified'] = 1.0 if o.get('decision') == 'FALSIFIED' else 0.0
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        if 'valid' in o:
            m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'm6bns-nop':
        # round 50 c18 of the M6 climb: the dispatch-cost measurement - n EMPTY dispatches per decode step (tools/m6bns_nop.py writes
        # the file); a PROFILE round: the cost of each arm in ms per token against kept, the slope in us per dispatch, the hypothesis by dT1000
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for key, v in (o.get('means') or {}).items():     # kept_d0, old_d0, nop250_d0 ... and the depth-7 means (reported only)
            m['tps/' + key] = f(v)
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_in_favour/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            d = a.get('cost_d0') or {}
            m['dT_ms/' + lab] = f(d.get('mean_ms'))
            m['dT_se_ms/' + lab] = f(d.get('se_ms'))
            m['dT_pairs_positive/' + lab] = f(d.get('pairs_positive'))
            m['per_dispatch_us/' + lab] = f(d.get('per_dispatch_us'))
            g7 = a.get('gain_d7_reported_only') or {}
            m['gain_d7_pct/' + lab] = f(g7.get('mean_pct'))
        c = o.get('cost') or {}
        sl = c.get('slope') or {}
        m['slope_us_per_dispatch'] = f(sl.get('mean_us_per_dispatch'))
        m['slope_se_us_per_dispatch'] = f(sl.get('se_us_per_dispatch'))
        m['slope_min_us'] = f(sl.get('min_us'))
        m['slope_max_us'] = f(sl.get('max_us'))
        m['dT1000_ms'] = f((c.get('dT1000_ms') or {}).get('mean_ms'))
        m['dT1000_se_ms'] = f((c.get('dT1000_ms') or {}).get('se_ms'))
        m['dT1000_pairs_positive'] = f((c.get('dT1000_ms') or {}).get('pairs_positive'))
        for h in ('CONFIRMED', 'FALSIFIED', 'UNRESOLVED'):
            m['hypothesis_' + h.lower()] = 1.0 if o.get('hypothesis') == h else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['measured'] = 1.0 if o.get('decision') == 'MEASURED' else 0.0
        m['kept'] = 0.0                 # a PROFILE round: nothing is kept whatever the reading
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        if 'valid' in o:
            m['valid'] = 1.0 if o.get('valid') else 0.0
        m['v3/kept_vs_r39_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k in ('m6bns-fasplit', 'm6bns-q2shape'):
        # round 43 c9 of the M6 climb: the FLASH_ATTN_EXT token-split arms (tools/m6bns_fasplit.py writes the file);
        # round 44 c10: the q2_0 MoE down GEMV thread-shape arms (tools/m6bns_q2shape.py writes the file)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_positive/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            m['gain_d7_pct/' + lab] = f((a.get('gain_d7_reported_only') or {}).get('mean_pct'))
            m['kept/' + lab] = 1.0 if a.get('decision') == 'KEPT' else 0.0
            m['revert/' + lab] = 1.0 if a.get('decision') == 'REVERT' else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['falsified'] = 1.0 if o.get('decision') == 'FALSIFIED' else 0.0
        m['v3/kept_vs_r39_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'm6bns-iq2pf':
        # round 51 c19 of the M6 climb: the MoE gate_up iq2_xxs GEMV with a software-pipelined chunk loop (pf2 / pf4) against the kept
        # arm at depth 0 (tools/m6bns_iq2pf.py writes the file); the candidate = the pf arm with the larger paired mean; KEPT / REVERT
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_in_favour/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            g7 = a.get('gain_d7_reported_only') or {}
            m['gain_d7_pct/' + lab] = f(g7.get('mean_pct'))
            g0 = a.get('gain_d0_vs_old') or {}
            m['gain_vs_old_pct/' + lab] = f(g0.get('mean_pct'))
            m['candidate/' + lab] = 1.0 if o.get('kept_arm') == lab else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['revert'] = 1.0 if o.get('decision') == 'REVERT' else 0.0
        for h in ('CONFIRMED', 'FALSIFIED', 'UNRESOLVED'):
            m['hypothesis_' + h.lower()] = 1.0 if o.get('hypothesis') == h else 0.0
        m['v3/kept_vs_r50_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'm6bns-fainner':
        # round 52 c20 of the M6 climb: the FLASH_ATTN_EXT vec kernel with its inner products in half (qk / hv) against the kept arm at
        # depth 0 (tools/m6bns_fainner.py writes the file); the candidate = the arm with the larger paired mean; KEPT / REVERT
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        g = o.get('kept_vs_old_d0') or {}
        m['gain_pct/kept_vs_old'] = f(g.get('mean_pct'))
        m['se_pct/kept_vs_old'] = f(g.get('se_pct'))
        for lab, a in (o.get('arms_decision') or {}).items():
            g = a.get('gain_d0') or {}
            m['gain_pct/' + lab] = f(g.get('mean_pct'))
            m['se_pct/' + lab] = f(g.get('se_pct'))
            m['pairs_in_favour/' + lab] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + lab] = f(g.get('n'))
            m['robust_gain_pct/' + lab] = f(g.get('robust_gain_pct'))
            g7 = a.get('gain_d7_reported_only') or {}
            m['gain_d7_pct/' + lab] = f(g7.get('mean_pct'))
            g0 = a.get('gain_d0_vs_old') or {}
            m['gain_vs_old_pct/' + lab] = f(g0.get('mean_pct'))
            m['candidate/' + lab] = 1.0 if o.get('kept_arm') == lab else 0.0
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        m['revert'] = 1.0 if o.get('decision') == 'REVERT' else 0.0
        for h in ('CONFIRMED', 'FALSIFIED', 'UNRESOLVED'):
            m['hypothesis_' + h.lower()] = 1.0 if o.get('hypothesis') == h else 0.0
        m['v3/kept_vs_r50_pct'] = f((o.get('v3') or {}).get('diff_pct'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_arms') else 0.0
    elif k == 'fk-step-budget':
        # fused-kernel climb round 1 (CAMPAIGN.md): the depth-0 STEP BUDGET on the M6 - per kernel kind commands, dispatches, bytes, GPU us
        # and GB/s per step under the per-kind instrumentation (tools/fk_step_budget.py writes the file); a profile: no verdict
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        t, ov, tot, b = o.get('tok_s') or {}, o.get('overhead') or {}, o.get('totals') or {}, o.get('bounds') or {}
        m['tps/mean'] = f(t.get('uninstrumented_mean'))
        m['T_ms_per_token'] = f(o.get('T_ms_per_token'))
        m['tps_spread_pct/plain_runs'] = f(t.get('uninstrumented_spread_pct'))
        m['overhead_ms/kind_arm'] = f(ov.get('kind_ms_per_step'))
        m['overhead_ms/cls_arm'] = f(ov.get('cls_ms_per_step'))
        m['overhead_pct/kind_arm'] = f(ov.get('kind_pct'))
        m['overhead_pct/cls_arm'] = f(ov.get('cls_pct'))
        m['overhead_us/command_buffer'] = f(ov.get('per_command_buffer_us'))
        m['E_ms/kind_table'] = f(tot.get('E_ms'))
        m['E_ms/class_table'] = f(ov.get('class_E_ms'))
        m['E_over_T/kind'] = f(ov.get('E_over_T'))
        m['cmd_per_step'] = f(tot.get('cmd_per_step'))
        m['disp_per_step'] = f(tot.get('disp_per_step'))
        m['nodes_per_step'] = f(tot.get('nodes_per_step'))
        m['GB_per_step'] = f(tot.get('GB_per_step'))
        m['C_GBps'] = f(b.get('C_GBps'))
        m['host_ms'] = f(b.get('host_ms'))
        m['T_min_ms'] = f(b.get('T_min_ms'))
        m['tok_s_max'] = f(b.get('tok_s_max'))
        tg = b.get('target') or {}
        m['cut_ms_needed'] = f(tg.get('cut_ms_needed'))
        m['reaches_target_at_C'] = (1.0 if tg['reaches_the_target_at_C'] else 0.0) if tg.get('reaches_the_target_at_C') is not None else 0.0
        tab = o.get('kind_table') or {}
        for k in sorted(tab, key=lambda q: -(tab[q].get('us_per_step') or 0))[:12]:
            s = re.sub(r'[^A-Za-z0-9]+', '_', k).strip('_')
            m['us_per_step/' + s] = f(tab[k].get('us_per_step'))
            m['MB_per_step/' + s] = f(tab[k].get('MB_per_step'))
            m['disp_per_step/' + s] = f(tab[k].get('disp_per_step'))
            m['gbs/' + s] = f(tab[k].get('gbs'))
            m['headroom_ms/' + s] = f((b.get('headroom_ms') or {}).get(k))
        m['delta_from_baseline_pct'] = f(o.get('delta_from_baseline_pct'))
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if all(v == ['280359ac9279c7e0'] for v in (o.get('v2') or {}).get('ids_per_run', {}).values()) and (o.get('v2') or {}).get('ids_per_run') else 0.0
    elif k == 'fk-ab':
        # fused-kernel climb, a fusion round (CAMPAIGN.md; tools/fk_ab.py writes the file): one binary = the standing bundle, six interleaved
        # A/B pairs at depth 0, control = new-ctrl-d0 (the kept env), candidate = new-<label>-d0 (the kept env + the round's switch);
        # KEEP at the +1.0 pct bar with se <= max(0.3, mean / 5), >= 5 of 6 pairs, ids identical; else REJECT; INVALID = the measurement broke
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        lab = str(o.get('decision_pair') or 'new-fx-d0 vs new-ctrl-d0').split(' ')[0][len('new-'):-len('-d0')] or 'fx'   # the arm label (c8, ...)
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
            m['n/' + name] = f(arm.get('n'))
        g = o.get('gain_d0') or {}
        m['gain_pct/' + lab + '_vs_ctrl'] = f(g.get('mean_pct'))
        m['se_pct/' + lab + '_vs_ctrl'] = f(g.get('se_pct'))
        m['se_limit_pct'] = f(g.get('se_limit_pct'))
        m['robust_gain_pct/' + lab + '_vs_ctrl'] = f(g.get('robust_gain_pct'))
        m['pairs_in_favour'] = f(g.get('pairs_in_favour'))
        m['n_pairs'] = f(g.get('n'))
        for key, name in (('fx_vs_old_d0', 'fx_vs_old'), ('ctrl_vs_old_d0', 'ctrl_vs_old'), ('gain_d7_reported_only', 'd7_' + lab + '_vs_ctrl')):
            gg = o.get(key) or {}
            m['gain_pct/' + name] = f(gg.get('mean_pct'))
            m['se_pct/' + name] = f(gg.get('se_pct'))
        red = (o.get('reduction') or [{}])[0] if o.get('reduction') else {}
        m['step_dispatches/ctrl'] = f(red.get('ctrl_step_dispatches'))
        m['step_dispatches/' + lab] = f(red.get('fx_step_dispatches'))
        m['dispatches_removed_per_step'] = f(red.get('removed'))
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['valid'] = 1.0 if o.get('valid') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_every_run') else 0.0
        m['kept'] = 1.0 if o.get('decision') == 'KEEP' else 0.0
        m['rejected'] = 1.0 if o.get('decision') == 'REJECT' else 0.0
        m['invalid'] = 1.0 if o.get('decision') == 'INVALID' else 0.0
        m['load_at_end'] = f((o.get('v3') or {}).get('load_at_end'))
        for c, v in ((o.get('v4') or {}).get('spread_pct') or {}).items():
            m['spread_pct/' + c] = f(v)
    elif k == 'm3uns-c12':
        # round 34 c12: the tuning-log A/B of the M3 Ultra climb (tools/m3uns_c12.py writes the file): the c6 A/B metrics plus the proof
        # of this round (the MUL_MV_ID_TUNING lines per decode run: 0 with the switch set, above 0 in the kept runs; identical step numbers)
        f = lambda x: 0.0 if x is None else float(x)      # noqa: E731
        for name, arm in (o.get('arms') or {}).items():
            m['tps/' + name] = f(arm.get('mean_tps'))
            m['tps_robust/' + name] = f(arm.get('robust_mean_tps'))
        for key, tag in (('gain_d0', 'decision'), ('gain_d0_vs_old', 'vs_old'), ('kept_vs_old_d0', 'kept_vs_old'), ('gain_d7', 'd7')):
            g = o.get(key) or {}
            m['gain_pct/' + tag] = f(g.get('mean_pct'))
            m['se_pct/' + tag] = f(g.get('se_pct'))
            m['pairs_positive/' + tag] = f(g.get('pairs_in_favour'))
            m['n_pairs/' + tag] = f(g.get('n'))
            m['robust_gain_pct/' + tag] = f(g.get('robust_gain_pct'))
        m['bar_pct'] = f(o.get('bar_pct'))
        m['kept'] = 1.0 if o.get('decision') == 'KEPT' else 0.0
        pr = o.get('proof') or {}
        for tag, name in (('new-kept-d0', 'kept_d0'), ('new-c12-d0', 'c12_d0'), ('new-kept-d7', 'kept_d7'), ('new-c12-d7', 'c12_d7')):
            m['proof/tuninglog_lines/' + name] = f((pr.get(tag) or {}).get('tuninglog'))
        ks = (o.get('kept_c6_step') or [None])[0]
        m['proof/step_dispatches'] = f(ks[0] if ks else None)
        m['proof/step_c6_groups'] = f(ks[1] if ks else None)
        m['proof/step_c6_elided'] = f(ks[2] if ks else None)
        m['proof/step_identical'] = 1.0 if o.get('step_identical') else 0.0
        m['proof_ok'] = 1.0 if o.get('proof_ok') else 0.0
        m['ids_identical'] = 1.0 if (o.get('v2') or {}).get('reference_in_all_six_arms') else 0.0
    return m


PROTOCOL = {'ab': 'ctx 4096, 64 greedy tokens, depth 7, reps 3, arms x 6, ids 280359ac9279c7e0',
             'm3uns-profile': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), reps 3, 6 un-instrumented runs + 2 per '
                              'instrumented arm, ids 280359ac9279c7e0',
             'm3uns-dispatch': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, six arms x 6 '
                               '(old-d7 | new-kept-d7 | new-kept-d0 | new-c6-d7 | new-c6-d0 | old-d0), decision new-c6-d0 vs new-kept-d0, '
                               'ids 280359ac9279c7e0',
             'm1u-null': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, a NULL A/B (one '
                         'binary, no patch) x 12 after a 10-minute sustained warm-up, ids 280359ac9279c7e0',
             'm3uns-c10': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), plain arm x 6, 3 arms x 2 (the kept switch plus one setting each: '+
                         'fusion table, graph optimizer, bf16 disabled), base the control, ids 280359ac9279c7e0',
             'm3uns-c11': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), plain arm x 6, base the control x 2 (the kept switch '+
                         'alone), a PROFILE round: three host call-stack samples of the server during plain-arm decodes, no verdict, ids 280359ac9279c7e0',
             'm6bns-c11': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), plain arm x 6, base the control x 2 (the kept switch '+
                         'alone), the host-side call-stack PROFILE on the M6 (round 38, both nodes): three samples, no verdict, ids 280359ac9279c7e0',
             'm3uns-c9': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), plain arm x 6, 16 arms x 2 (the kept switch plus one knob each), base the control, '
                         'ids 280359ac9279c7e0',
             'm6bns-fasplit': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, eight arms x 6 '
                              '(old-d7 | new-<label>-d7 for kept, s2, s4 | new-<label>-d0 for the same | old-d0), the FLASH_ATTN_EXT split key '
                              'GGML_METAL_FA_VEC_NSG of the bundle 325874c7ea79 on the round-42 kept env, GGML_METAL_C6_DISPATCH=1 in every new arm',
             'm6bns-q2shape': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, ten cells x 6 '
                              '(old-d7 | new-<label>-d7 for kept, s1, s4, s1r4 | new-<label>-d0 for the same | old-d0), the q2_0 expert GEMV shape keys '
                              'GGML_METAL_Q2_0_MV_NSG / _NR0 of the bundle fadc24a9bafb on the round-42 kept env, GGML_METAL_C6_DISPATCH=1 in every new arm',
             'm6bns-mulmvshape': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, fourteen arms x 6 '
                              '(old-d7 | new-<label>-d7 for kept, sk1, sk1r4, sk1r8, sk2, sk2r4 | new-<label>-d0 for the same | old-d0), '
                              'the shape knobs GGML_METAL_MUL_MV_SMALL_K / _NSG / _NR0 of the bundle 41ad949f4e90, GGML_METAL_C6_DISPATCH=1 in every new arm',
             'm6bns-rpt': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, twelve cells x 6 '
                          '(old-d7 | new-<label>-d7 for kept, rpt32, rpt64, rpt128, rpt256 | new-<label>-d0 for the same | old-d0), '
                          'the one-row-per-thread kernel of the bundle a95fe8830249 behind GGML_METAL_MUL_MV_Q8_RPT=64 and GGML_METAL_MUL_MV_Q8_RPT_TG=<32|64|128|256> '
                          'on the round-42 kept env, GGML_METAL_C6_DISPATCH=1 in every new arm, decision each new-<label>-d0 vs new-kept-d0',
             'm6bns-nop': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, ten cells x 6 '
                          '(old-d7 | new-<label>-d7 for kept, nop250, nop500, nop1000 | new-<label>-d0 for the same | old-d0), '
                          'n EMPTY dispatches per decode step on the first command buffer of every graph compute (the bundle b93c5aca1ea2, '
                          'GGML_METAL_NOP_DISPATCHES=<n>, default 0 = the standing path), GGML_METAL_C6_DISPATCH=1 in every new arm; a PROFILE round: '
                          'the cost of each arm against new-kept-d0 in ms per token, the slope over n = 0/250/500/1000 in us per dispatch, '
                          'the hypothesis by dT1000 (>= 3.0 ms CONFIRMED, below 1.0 ms FALSIFIED); nothing is kept',
             'm6bns-iq2var': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, sixteen arms x 6 '
                              '(old-d7 | new-<label>-d7 for kept, off, ruoh, r8, v1, ru, cgbal | new-<label>-d0 for the same | old-d0), '
                              'decision each new-<label>-d0 vs new-kept-d0, ids 280359ac9279c7e0',
             'm6bns-iq2mode': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, eight cells x 6 '
                              '(old-d7 | new-<label>-d7 for kept, cg, f4c | new-<label>-d0 for the same | old-d0), '
                              'environment-only on the standing bundle 41ad949f4e90: GGML_METAL_IQ2XXS_MV=<mode>[_oh] (cg, f4c_oh; kept = the selector unset, cg_oh) on the round-42 kept env, '
                              'GGML_METAL_C6_DISPATCH=1 in every new arm, decision each new-<label>-d0 vs new-kept-d0, ids 280359ac9279c7e0',
             'm6bns-iq2pf': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, eight cells x 6 '
                              '(old-d7 | new-<label>-d7 for kept, pf2, pf4 | new-<label>-d0 for the same | old-d0), the software-pipelined '
                              'chunk loop of the MoE gate_up iq2_xxs GEMV of the bundle 2294f890b023 behind GGML_METAL_IQ2XXS_MV=<pf2|pf4> on the kept env, '
                              'GGML_METAL_C6_DISPATCH=1 in every new arm (kept = the selector unset, cg_oh), decision each new-<label>-d0 vs new-kept-d0, '
                              'the candidate = the larger paired mean; KEPT at the +1.0 pct bar as written, else REVERT',
             'm6bns-fainner': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, eight cells x 6 '
                              '(old-d7 | new-<label>-d7 for kept, qk, hv | new-<label>-d0 for the same | old-d0), the inner products of the '
                              'FLASH_ATTN_EXT vec kernel of the bundle 9560744f4f04 in half behind GGML_METAL_FA_VEC_INNER=<qk|hv> on the kept env, '
                              'GGML_METAL_C6_DISPATCH=1 in every new arm (kept = the selector unset, f32), decision each new-<label>-d0 vs new-kept-d0, '
                              'the candidate = the larger paired mean; KEPT at the +1.0 pct bar as written, else REVERT',
             'm3uns-c12': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, six arms x 6 '
                          '(old-d7 | new-kept-d7 | new-kept-d0 | new-c12-d7 | new-c12-d0 | old-d0), decision new-c12-d0 vs new-kept-d0, '
                          'the per-lookup MUL_MV_ID_TUNING stderr write behind GGML_METAL_C12_NO_TUNING_LOG, ids 280359ac9279c7e0',
             'fk-ab': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation; depth 7 reported only), reps 3, six arms x 6 '
                      '(old-d7 | new-ctrl-d7 | new-ctrl-d0 | new-<label>-d7 | new-<label>-d0 | old-d0), one binary = the standing bundle, '
                      'control = new-ctrl-d0 (the kept env), candidate = new-<label>-d0 (the kept env + the round switch), decision candidate vs '
                      'control at +1.0 pct (se <= max(0.3, mean/5), >= 5 of 6 pairs, ids 280359ac9279c7e0 in every run): KEEP, else REJECT',
             'fk-step-budget': 'ctx 4096, 64 greedy tokens, depth 0 (no speculation), reps 3, 6 un-instrumented runs + 2 class-instrumented '
                               '(SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1) + 2 kind-instrumented runs (SKIPPY_OPPROFILE=8 GGML_METAL_OP_PROFILE=2: one '
                               'command buffer per fusion pattern), the standing bundle 58f0be0e2673 + dspark-opkind.patch, ids 280359ac9279c7e0; '
                               'a profile (no verdict): per kernel kind commands, dispatches, bytes, GPU us and GB/s per step, the ceiling at C'}


def parse_time(s):
    if not s:
        return None
    try:
        return int(time.mktime(time.strptime(s[:19], '%Y-%m-%dT%H:%M:%S'))) * 1000
    except ValueError:
        return None


def plan(files):
    out = []
    for f in files:
        o = json.load(open(R + f))
        j = json.load(open(D + '/fleet-jobs-all.json'))
        job = next((x for x in j if x['id'] == o['job']), {})
        node = (o.get('ab') or {}).get('node') or o.get('node') or {}        # an A/B file carries it under `ab`; a profile file at the top
        if not isinstance(node, dict):                                      # a nodeprof file carries the node NAME only (round 34 c3)
            node = {}
        tags = {'fleet.job_id': o['job'], 'fleet.job_name': o['job_name'], 'fleet.result_file': f,
                'fleet.kind': o['kind'], 'fleet.machine': str(job.get('machine') or ''), 'fleet.rerun_of': str(o.get('rerun_of') or ''),
                'mlflow.runName': f.replace('.json', '')}
        params = {'candidate': str(o.get('candidate') or ''), 'node_model': str(node.get('model', '')),
                  'node_brand': str(node.get('brand', '')), 'node_mem_gb': str(node.get('mem_gb', '')),
                  'protocol': PROTOCOL.get(o['kind'], PROTOCOL['ab']),
                  'rebuilt_from': 'the job log copied from the lab control plane', 'log_sha256': o['log_sha256']}
        out.append({'file': f, 'tags': tags, 'params': params, 'metrics': rounds(o),
                    'start_time': parse_time(o.get('ended_at') or o.get('created_at')),
                    'log': os.path.exists('%s/%s.log' % (D + '/job-logs', o['job']))})
    return out


def main():
    write = '--write' in sys.argv
    want = [a for a in sys.argv[1:] if a.endswith('.json')]
    files = sorted(want or (f for f in os.listdir(R) if f.endswith('.json')))
    jobs = plan(files)
    jobs = [x for x in jobs if x['metrics'] or '--all' in sys.argv]
    for x in jobs:
        print('%-38s %3d metrics  artifacts %s' % (x['file'][:38], len(x['metrics']), 'result.json + job.log' if x['log'] else 'result.json'))
    print('experiment %s | %d runs planned | tracking URI set: %s' % (EXP, len(jobs), bool(os.environ.get('MLFLOW_TRACKING_URI'))))
    if not write:
        return
    from mlflow.tracking import MlflowClient
    mlflow = __import__('mlflow')
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXP)
    exp_id = exp.experiment_id if exp else client.create_experiment(EXP)
    ts = lambda: int(time.time() * 1000)
    for x in jobs:
        rid = client.create_run(exp_id, start_time=x['start_time'] or ts(), tags=x['tags'])
        for k, v in x['params'].items():
            if v:
                client.log_param(rid.info.run_id, k, v)
        for k, v in x['metrics'].items():
            client.log_metric(rid.info.run_id, k, float(v), timestamp=x['start_time'] or ts())
        client.log_artifact(rid.info.run_id, R + x['file'], artifact_path='result')
        if x['log']:
            client.log_artifact(rid.info.run_id, '%s/%s.log' % (D + '/job-logs', json.load(open(R + x['file']))['job']), artifact_path='log')
        client.set_terminated(rid.info.run_id, 'FINISHED')
        x['run_id'] = rid.info.run_id
        print('logged', x['file'][:38], x['run_id'])
    # record/mlflow-runs.json is the complete map {result file: run id}: earlier writes are kept (it used to hold only the last write's)
    p = D + '/record/mlflow-runs.json'
    runs_of = json.load(open(p)) if os.path.exists(p) else {}
    runs_of.update({x['file']: x['run_id'] for x in jobs})
    json.dump(runs_of, open(p, 'w'), indent=1)
    runs = client.search_runs([exp_id], filter_string="tags.fleet.kind ILIKE ''", max_results=500) or client.search_runs([exp_id], max_results=500)
    print('read back: %d runs in the experiment %s' % (len(runs), exp_id))
    spot = [x for x in jobs if x['file'] == 'fleet-r25-m1ultra.json']
    if spot:
        r = client.get_run(spot[0]['run_id'])
        v = r.data.metrics.get('tps/defaults')
        want_v = spot[0]['metrics']['tps/defaults']
        print('spot check fleet-r25-m1ultra tps/defaults: logged %.3f, read back %s' % (want_v, v))
        assert v is not None and abs(v - want_v) < 0.01, 'spot check mismatch'


if __name__ == '__main__':
    main()

"""Index explicitly listed project sources. Default operation checks the existing index."""
import csv
import hashlib
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INDEX = HERE / 'evidence.csv'
SOURCES = """II-III|Early benchmarks and PHASE history|EXPERIMENTATION_HISTORY.md src/models/attention.py src/models/sct_rdt.py scripts/v99_reconcile.py scripts/v991_fit.py
IV|PHASE sparse studies and acquisition|v10/REVIEW.md v101/REVIEW.md v102/REVIEW.md v103/REVIEW.md v104/REVIEW.md v105/REVIEW.md v101_102a/REVIEW.md v101_102b/REVIEW.md v101_102c/REVIEW.md v101_102d/REVIEW.md v101_102e/REVIEW.md v104f_graph/REVIEW.md v104g_graph/REVIEW.md v101_102h/REVIEW.md v101_102i/REVIEW.md v104j/REVIEW.md v101_102k/REVIEW.md v101_102l/REVIEW.md v10_m/README.md v10_qml/README.md
IV|PHASE negative results and qualification design|v10_n/README.md v10_nplus/README.md v10_npp/README.md v10_nppp/README.md v10_n4/README.md v10_n5/README.md v10_n6_review/README.md v10_n6_review/correction.md v10_n7_review/README.md v10_n8/README.md v10_n8_qualification_102/README.md
IV|Observation-aware sequence and errata|observation_aware_v01/DESIGN.md observation_aware_v01/README.md observation_aware_v02/bank/pilot01_summary.csv observation_aware_v03/README.md observation_aware_v04/README.md observation_aware_v05/README.md observation_aware_v06/README.md observation_aware_v07/README.md observation_aware_v07_1/README.md observation_aware_v07_2/README.md observation_aware_v07_3/README.md observation_aware_v07_4/README.md oanet_0.8/ERRATA_0.7.4.md oanet_0.8/results/phase6_summary.md oanet_0.8/results/recall_review.md
II and IV|OANet 0.9 local survey tests and transfer|oanet_0.9/README.md oanet_0.9/DESIGN.md oanet_0.9/PROTOCOL.md oanet_0.9/SOURCES.md oanet_0.9/features.py oanet_0.9/results/counts.csv oanet_0.9/results/stress.csv oanet_0.9/audit/REVIEW.md oanet_0.9/output/explain/quantum_comparison.csv
V-VI|Physical fitting and matched comparisons|ibc_comparison/README.md ibc_comparison/PIVOT.md ibc_comparison/physics.py ibc_comparison/PRECISION.md ibc_comparison/precision/validation.csv ibc_comparison/pivot/phase_metrics.csv ibc_comparison/pivot/binary_metrics.csv ibc_comparison/pivot/survey_metrics.csv ibc_comparison/precision/paired.csv ibc_comparison/precision/paired_intervals.csv
VI|Historical interventions and automatic decisions|ibc_comparison/EXTENDED.md ibc_comparison/extended/physics_signals.csv ibc_comparison/extended/specialists.csv ibc_comparison/AUTOMATIC.md ibc_comparison/automatic/development_metrics.csv ibc_comparison/direct/README.md ibc_comparison/direct/metrics.csv ibc_comparison/direct/discrimination.csv
VI|Spectral support and reference-library diagnostics|ibc_comparison/direct/spectral_metrics.csv ibc_comparison/direct/challenge/results.csv ibc_comparison/direct/spectral_coverage.csv
VII|Admission and calibration|risk_control/NP_METHOD.md sparse/TIME_MOD_ATTNN_REPORT.md risk_control/temporal.py risk_control/physical.py validation/CHRONOLOGICAL_RESULTS.md validation/DISTRIBUTION_SHIFT.md verification/TWO_PHASE_DESIGN.md audit/GENERALIZATION_DECISION.md
VII-VIII and XII|Physical ranking and extraction shift|tail_physical/GATE_D.md tail_physical/GATE_E.md tail_physical/E/fit.py tail_physical/E_CONFIG.json
IX|Host association and development|host_dev/GATE_H0.md host_dev/H0_PREREGISTRATION.md host_dev/H0B_REPORT.md host_dev/H0B_GEOMETRY.md host_dev/LEAK_SCREEN.md host_dev/H1_RETROSPECTIVE.md host_dev/GATE_H2.md host_dev/RANDOM_CV.md host_dev/H2_CONFIRMATORY_DRAFT.md
IX-X|Confirmation and matched comparator|host_dev/confirmation/README.md host_dev/confirmation/SAMPLING.md host_dev/confirmation/PREREGISTRATION.md host_dev/confirmation/forecast/power.json host_dev/confirmation/results/queues.csv host_dev/confirmation/results/testing.json host_dev/confirmation/nested.py host_dev/a_spp.py host_dev/a_input.py host_dev/photo_screen.py host_dev/verify.py host_dev/host_fit.py
X|Delayed host analyses|host_dev/host_exploration/README.md host_dev/host_exploration/APPENDIX.md host_dev/host_exploration/results/metrics.csv
XI|Selection on opened development data only|g7_round/GATE_S.md
XI-XII|Archived outcomes and exploratory summaries|posthoc_audit/paper/OANet.tex posthoc_audit/LIMITATIONS.md posthoc_audit/tables/taxonomy.csv posthoc_audit/tables/registry_recall.csv posthoc_audit/tables/pairwise_inventory.csv posthoc_audit/paper/shared_misses.pdf"""

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def render():
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator='\n')
    out.writerow(['section', 'subject', 'project_relative_path', 'sha256', 'bytes'])
    seen = set()
    for entry in SOURCES.splitlines():
        section, subject, paths = entry.split('|')
        for name in paths.split():
            file = ROOT / name
            if file.is_symlink() or not file.resolve().is_relative_to(ROOT) or name in seen:
                raise ValueError(name)
            seen.add(name)
            out.writerow([section, subject, name, digest(file), file.stat().st_size])
    return buf.getvalue()

if __name__ == '__main__':
    current = render()
    if sys.argv[1:] == ['--create']:
        with INDEX.open('x', encoding='utf8', newline='') as stream:
            stream.write(current)
    elif len(sys.argv) != 1:
        raise SystemExit('Usage: python evidence.py [--create]')
    if current != INDEX.read_text(encoding='utf8'):
        raise SystemExit('At least one source differs from the indexed snapshot.')
    print('Verified', len(current.splitlines())-1, 'sources against evidence.csv')
